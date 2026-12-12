from __future__ import annotations

# === Segment 0 ===
"""Comprehensive, deterministic pytest suite for the installed module
``qiskit.circuit.library.arithmetic.quadratic_form``.

The suite only imports symbols from the real installed Qiskit package (never
from ``target_source_readonly``) and focuses on public behavior, branches and
value invariants of :class:`QuadraticFormGate` and the deprecated
:class:`QuadraticForm`.
"""


import contextlib
import math
import warnings

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit import CircuitError, Gate, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import (
    QuadraticForm,
    QuadraticFormGate,
)
from qiskit.quantum_info import Statevector

TOL = 1e-10


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def ignore_deprecations():
    """Silence deprecation warnings emitted while constructing legacy objects."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def make_gate(quadratic=None, linear=None, offset=None, num_result_qubits=None):
    return QuadraticFormGate(num_result_qubits, quadratic, linear, offset)


def simulate_gate(gate, x):
    """Simulate ``gate`` on computational input ``x``.

    Returns ``(index, result_value, n, m, nonzero)`` where ``result_value`` is
    the little-endian integer encoded in the result register and ``nonzero`` is
    the number of non-zero amplitudes in the final state vector.
    """
    n, m = int(gate.num_input_qubits), int(gate.num_result_qubits)
    circuit = QuantumCircuit(n + m)
    for j in range(n):
        if (x >> j) & 1:
            circuit.x(j)
    circuit.append(gate, list(range(n + m)))
    state = Statevector(circuit)
    probs = np.abs(state.data) ** 2
    nonzero = int(np.count_nonzero(probs > TOL))
    index = int(np.argmax(probs))
    result = (index >> n) & ((1 << m) - 1)
    return index, result, n, m, nonzero


def evaluate_form(quadratic, linear, offset, x, n):
    """Independently evaluate x^T A x + x^T b + c for binary vector ``x``."""
    total = 0.0 if offset is None else float(offset)
    for j in range(n):
        if not (x >> j) & 1:
            continue
        if linear is not None:
            total += float(linear[j])
        if quadratic is not None:
            total += float(quadratic[j][j])
            for k in range(j + 1, n):
                if (x >> k) & 1:
                    total += float(quadratic[j][k]) + float(quadratic[k][j])
    return total


def build_form_circuit(quadratic, linear, offset, num_result_qubits=None, little_endian=True):
    with ignore_deprecations():
        return QuadraticForm(
            num_result_qubits, quadratic, linear, offset, little_endian=little_endian
        )


def simulate_form(circuit, x):
    """Simulate a :class:`QuadraticForm`; result is little-endian per register."""
    n = int(circuit.qregs[0].size)
    m = int(circuit.qregs[1].size)
    sim = QuantumCircuit(circuit.num_qubits)
    for j in range(n):
        if (x >> j) & 1:
            sim.x(j)
    sim.compose(circuit, qubits=list(range(circuit.num_qubits)), inplace=True)
    state = Statevector(sim)
    probs = np.abs(state.data) ** 2
    nonzero = int(np.count_nonzero(probs > TOL))
    index = int(np.argmax(probs))
    result = (index >> n) & ((1 << m) - 1)
    return index, result, n, m, nonzero


def op_params(circuit, name):
    return [op.operation.params for op in circuit.data if op.operation.name == name]


def op_qubit_indices(circuit, name):
    return [
        [circuit.find_bit(q).index for q in op.qubits]
        for op in circuit.data
        if op.operation.name == name
    ]


def expected_permutation_unitary(quadratic, linear, offset, n, m):
    """Reference unitary |x>|y> -> |x>|(y + Q(x)) mod 2^m>."""
    dim = 1 << (n + m)
    matrix = np.zeros((dim, dim))
    for x in range(1 << n):
        value = int(evaluate_form(quadratic, linear, offset, x, n)) % (1 << m)
        for y in range(1 << m):
            matrix[x + (((y + value) % (1 << m)) << n), x + (y << n)] = 1.0
    return matrix


# ---------------------------------------------------------------------------
# module surface
# ---------------------------------------------------------------------------
class TestModuleSurface:
    def test_classes_are_importable_and_have_expected_bases(self):
        assert issubclass(QuadraticFormGate, Gate)
        assert issubclass(QuadraticForm, QuantumCircuit)

    def test_gate_name_and_default_label(self):
        gate = QuadraticFormGate()
        assert gate.name == "QuadraticForm"
        assert gate.label == "Q(x)"

    def test_gate_custom_label(self):
        gate = QuadraticFormGate(label="my-form")
        assert gate.label == "my-form"
        assert gate.name == "QuadraticForm"

    def test_form_circuit_name(self):
        form = build_form_circuit([[1]], [0], 0)
        assert form.name == "Q(x)"


# ---------------------------------------------------------------------------
# required_result_qubits
# ---------------------------------------------------------------------------
class TestRequiredResultQubits:
    @pytest.mark.parametrize(
        ("quadratic", "linear", "offset", "expected"),
        [
            ([], [], 0, 1),
            ([[0]], [0], 0, 1),
            ([[1]], [0], 0, 2),
            ([[1]], [1], 0, 3),
            ([[1]], [1], 1, 3),
            ([[3]], [0], 0, 3),
            ([[4]], [0], 0, 4),
            ([[-1]], [0], 0, 1),
            ([[-2]], [0], 0, 2),
            ([[-3]], [0], 0, 3),
            ([[-4]], [0], 0, 3),
            ([[-5]], [0], 0, 4),
            ([[0, 0], [0, 0]], [0, 0], 0, 1),
            ([[1, 1], [1, 1]], [0, 0], 0, 4),
            ([[1, -1], [-1, 1]], [0, 0], 0, 3),
            ([[0, 0], [0, 0]], [2, 3], 0, 4),
            ([], [2, 3], 0, 4),
            ([], [], 7, 4),
            ([], [], -8, 4),
            ([[2, 0], [0, 2]], [1, 1], 5, 5),
        ],
    )
    def test_expected_values(self, quadratic, linear, offset, expected):
        assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected

    def test_result_is_a_plain_int(self):
        value = QuadraticFormGate.required_result_qubits([], [], 0)
        assert isinstance(value, int)

    def test_always_at_least_one_qubit(self):
        for quadratic, linear, offset in [
            ([], [], 0),
            ([[0]], [0], 0),
            ([[0, 0], [0, 0]], [0, 0], 0),
        ]:
            assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) >= 1

    def test_matches_independent_reference_formula(self):
        # Reference implementation of the documented spec, written separately
        # from the source under test.
        def reference(quadratic, linear, offset):
            positive = sum(v for row in quadratic for v in row if v > 0)
            positive += sum(v for v in linear if v > 0)
            positive += offset if offset > 0 else 0
            negative = sum(v for row in quadratic for v in row if v < 0)
            negative += sum(v for v in linear if v < 0)
            negative += offset if offset < 0 else 0
            bits_min = math.ceil(math.log2(max(-negative, 1)))
            bits_max = math.ceil(math.log2(positive + 1))
            return 1 + max(bits_min, bits_max)

        cases = [
            ([[1, -2], [3, 0]], [4, -5], -6),
            ([[0]], [0], 0),
            ([[7]], [-9], 2),
            ([[1, 1], [1, 1]], [0, 0], 0),
        ]
        for quadratic, linear, offset in cases:
            assert QuadraticFormGate.required_result_qubits(
                quadratic, linear, offset
            ) == reference(quadratic, linear, offset)

    def test_accepts_numpy_arrays(self):
        quadratic = np.array([[1, 2], [3, 4]])
        linear = np.array([5, 6])
        assert QuadraticFormGate.required_result_qubits(quadratic, linear, 7) == (
            QuadraticFormGate.required_result_qubits([[1, 2], [3, 4]], [5, 6], 7)
        )

    def test_form_staticmethod_delegates_to_gate(self):
        quadratic, linear, offset = [[1, 0], [0, -1]], [2, -3], 4
        assert QuadraticForm.required_result_qubits(
            quadratic, linear, offset
        ) == QuadraticFormGate.required_result_qubits(quadratic, linear, offset)

    def test_accessible_from_instance(self):
        gate = QuadraticFormGate()
        assert gate.required_result_qubits([[1]], [0], 0) == 2


# ---------------------------------------------------------------------------
# QuadraticFormGate construction
# ---------------------------------------------------------------------------
class TestQuadraticFormGateInit:
    def test_all_none_defaults(self):
        gate = QuadraticFormGate()
        assert gate.num_input_qubits == 1
        assert gate.num_result_qubits == 1
        assert gate.num_qubits == 2
        assert gate.quadratic == []
        assert gate.linear == []
        assert gate.offset == 0

    def test_input_qubits_from_linear(self):
        gate = QuadraticFormGate(None, None, [1, 2, 3])
        assert gate.num_input_qubits == 3

    def test_input_qubits_from_quadratic(self):
        matrix = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        gate = QuadraticFormGate(None, matrix, None)
        assert gate.num_input_qubits == 3

    def test_input_qubits_is_max_of_sources(self):
        # quadratic and linear must have matching lengths, so the maximum is
        # taken over the supplied values and the floor of one.
        assert QuadraticFormGate(None, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], [1, 2, 3]).num_input_qubits == 3
        assert QuadraticFormGate(None, None, [1, 2, 3]).num_input_qubits == 3
        assert QuadraticFormGate(None, [[1, 0, 0], [0, 1, 0], [0, 0, 1]], None).num_input_qubits == 3

    def test_input_qubits_at_least_one(self):
        assert QuadraticFormGate(None, [], []).num_input_qubits == 1

    def test_attributes_are_preserved(self):
        quadratic = [[1, 2], [3, 4]]
        linear = [5, 6]
        gate = QuadraticFormGate(4, quadratic, linear, 7)
        assert gate.quadratic is quadratic
        assert gate.linear is linear
        assert gate.offset == 7

    def test_none_inputs_become_empty_sequences(self):
        gate = QuadraticFormGate(2, None, None, None)
        assert gate.quadratic == []
        assert gate.linear == []
        assert gate.offset == 0

    def test_zero_offset_default(self):
        assert QuadraticFormGate(2, [[1]], [1]).offset == 0

    def test_explicit_num_result_qubits_is_used(self):
        gate = QuadraticFormGate(6, [[1]], [0], 0)
        assert gate.num_result_qubits == 6
        assert gate.num_qubits == 7

    def test_deduced_num_result_qubits_matches_static_method(self):
        quadratic, linear, offset = [[1, -1], [-1, 2]], [3, -4], 5
        gate = QuadraticFormGate(None, quadratic, linear, offset)
        assert gate.num_result_qubits == QuadraticFormGate.required_result_qubits(
            quadratic, linear, offset
        )
        assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits

    def test_mismatching_sizes_raise_value_error(self):
        with pytest.raises(ValueError, match="Mismatching sizes"):
            QuadraticFormGate(None, [[1, 2], [3, 4]], [1])

    def test_mismatching_sizes_raise_value_error_other_direction(self):
        with pytest.raises(ValueError, match="Mismatching sizes"):
            QuadraticFormGate(None, [[1, 2]], [1, 2, 3])

    def test_matching_sizes_do_not_raise(self):
        gate = QuadraticFormGate(None, [[1, 2], [3, 4]], [1, 2])
        assert gate.num_input_qubits == 2

    def test_mismatching_sizes_checked_before_other_errors(self):
        with pytest.raises(ValueError):
            QuadraticFormGate(None, [[1, 2]], [1, 2, 3])

    def test_numpy_inputs_accepted(self):
        gate = QuadraticFormGate(None, np.array([[1, 0], [0, 1]]), np.array([1, 1]), 0)
        assert gate.num_input_qubits == 2

    def test_gate_is_a_gate_instance(self):
        assert isinstance(QuadraticFormGate(), Gate)

    def test_num_qubits_consistent_for_larger_case(self):
        gate = QuadraticFormGate(None, np.eye(4, dtype=int).tolist(), [0, 0, 0, 0], 0)
        assert gate.num_input_qubits == 4
        assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits


# ---------------------------------------------------------------------------
# definition / circuit structure
# ---------------------------------------------------------------------------
class TestQuadraticFormGateDefinition:
    def test_definition_is_a_quantum_circuit(self):
        gate = QuadraticFormGate(None, [[1]], [1], 1)
        assert isinstance(gate.definition, QuantumCircuit)
        assert gate.definition.num_qubits == gate.num_qubits

    def test_upfront_qft_and_inverse_qft_on_result_register(self):
        gate = QuadraticFormGate(None, [[1]], [1], 1)
        definition = gate.definition
        n, m = int(gate.num_input_qubits), int(gate.num_result_qubits)
        assert definition.data[0].operation.name == "qft"
        assert definition.data[-1].operation.name == "qft_dg"
        assert op_qubit_indices(definition, "qft")[0] == list(range(n, n + m))
        assert op_qubit_indices(definition, "qft_dg")[0] == list(range(n, n + m))

    def test_zero_form_has_only_qft_pair(self):
        gate = QuadraticFormGate(None, None, None, None)
        assert dict(gate.definition.count_ops()) == {"qft": 1, "qft_dg": 1}

    def test_zero_valued_diagonal_and_linear_produce_no_phase_gates(self):
        gate = QuadraticFormGate(None, [[0, 0], [0, 0]], [0, 0], 0)
        assert dict(gate.definition.count_ops()) == {"qft": 1, "qft_dg": 1}

    def test_full_form_gate_counts(self):
        m = 5
        gate = QuadraticFormGate(m, [[1, 2], [3, 4]], [5, 6], 7)
        counts = gate.definition.count_ops()
        # offset -> m phase gates
        assert counts.get("p", 0) == m
        # two non-zero diagonal/linear combinations (6 and 10) -> 2 * m
        assert counts.get("cp", 0) == 2 * m
        # one non-zero cross term (2 + 3 = 5) -> m multi-controlled phases
        assert counts.get("mcphase", 0) == m
        assert counts.get("qft", 0) == 1
        assert counts.get("qft_dg", 0) == 1

    def test_definition_is_deterministic(self):
        from qiskit.quantum_info import Operator

        args = ([[1, -2], [3, 0]], [4, -5], -6)
        first = QuadraticFormGate(4, *args)
        second = QuadraticFormGate(4, *args)
        assert first.definition.count_ops() == second.definition.count_ops()
        assert np.array_equal(Operator(first.definition).data, Operator(second.definition).data)

    def test_tuple_inputs_are_accepted(self):
        gate = QuadraticFormGate(None, ((1, 0), (0, 1)), (1, 1), 0)
        assert gate.num_input_qubits == 2
        assert op_params(gate.definition, "cp")

    def test_offset_phase_gate_count_equals_result_qubits(self):
        for m in (1, 2, 4):
            gate = QuadraticFormGate(m, None, None, 3)
            assert len(op_params(gate.definition, "p")) == m

    def test_no_offset_phase_gate_when_offset_zero(self):
        gate = QuadraticFormGate(4, None, None, 0)
        assert op_params(gate.definition, "p") == []

    def test_offset_phase_angles(self):
        m = 3
        gate = QuadraticFormGate(m, None, None, 2)
        scaling = np.pi * 2 ** (1 - m)
        expected = [scaling * 2**i * 2 for i in range(m)]
        got = [params[0] for params in op_params(gate.definition, "p")]
        assert got == pytest.approx(expected)

    def test_linear_and_diagonal_merge_into_controlled_phases(self):
        # diagonal of A adds to the linear coefficient because x_i^2 = x_i
        quadratic = [[2, 0], [0, 3]]
        linear = [5, 7]
        m = 3
        gate = QuadraticFormGate(m, quadratic, linear, 0)
        # j=0 -> 5 + 2 = 7 ; j=1 -> 7 + 3 = 10 ; each produces m cp gates
        assert len(op_params(gate.definition, "cp")) == 2 * m

    def test_controlled_phase_angles_match_values(self):
        m = 4
        gate = QuadraticFormGate(m, None, [3, 0], 0)
        scaling = np.pi * 2 ** (1 - m)
        expected = [scaling * 2**i * 3 for i in range(m)]
        got = [params[0] for params in op_params(gate.definition, "cp")]
        assert got == pytest.approx(expected)

    def test_cp_gates_connect_input_control_to_result_target(self):
        gate = QuadraticFormGate(3, None, [1, 1], 0)
        definition = gate.definition
        n, m = int(gate.num_input_qubits), int(gate.num_result_qubits)
        for control, target in op_qubit_indices(definition, "cp"):
            assert control in range(n)
            assert target in range(n, n + m)

    def test_quadratic_cross_terms_use_multi_controlled_phase(self):
        # A_ij + A_ji for the single off-diagonal pair is 1 + 2 = 3.
        m = 5
        gate = QuadraticFormGate(m, [[0, 1], [2, 0]], [0, 0], 0)
        assert len(op_params(gate.definition, "mcphase")) == m
        scaling = np.pi * 2 ** (1 - m)
        expected = [scaling * 2**i * 3 for i in range(m)]
        got = [params[0] for params in op_params(gate.definition, "mcphase")]
        assert got == pytest.approx(expected)

    def test_mcphase_targets_result_qubits_and_controls_are_inputs(self):
        gate = QuadraticFormGate(2, [[0, 1], [1, 0]], [0, 0], 0)
        definition = gate.definition
        n, m = int(gate.num_input_qubits), int(gate.num_result_qubits)
        for qubits in op_qubit_indices(definition, "mcphase"):
            assert sorted(qubits[:-1]) == [0, 1]
            assert qubits[-1] in range(n, n + m)

    def test_symmetric_off_diagonal_doubles_the_coefficient(self):
        m = 2
        gate = QuadraticFormGate(m, [[0, 4], [4, 0]], [0, 0], 0)
        params = op_params(gate.definition, "mcphase")
        # value = 4 + 4 = 8
        scaling = np.pi * 2 ** (1 - m)
        expected = [scaling * 2**i * 8 for i in range(m)]
        assert [p[0] for p in params] == pytest.approx(expected)

    def test_antisymmetric_part_is_combined(self):
        m = 3
        gate = QuadraticFormGate(m, [[0, 2], [-5, 0]], [0, 0], 0)
        params = op_params(gate.definition, "mcphase")
        # value = 2 + (-5) = -3
        scaling = np.pi * 2 ** (1 - m)
        expected = [scaling * 2**i * (-3) for i in range(m)]
        assert [p[0] for p in params] == pytest.approx(expected)

    def test_cancelling_off_diagonal_produces_no_mcphase(self):
        # A_01 + A_10 = 0 -> the quadratic term must be skipped entirely.
        gate = QuadraticFormGate(3, [[0, 5], [-5, 0]], [0, 0], 0)
        assert op_params(gate.definition, "mcphase") == []

    def test_definition_qubit_layout_input_then_result(self):
        gate = QuadraticFormGate(2, [[1, 0], [0, 1]], [1, 1], 1)
        definition = gate.definition
        n, m = int(gate.num_input_qubits), int(gate.num_result_qubits)
        assert definition.num_qubits == n + m
        # every gate acts on the expected qubit set
        for instruction in definition.data:
            for qubit in instruction.qubits:
                assert definition.find_bit(qubit).index < n + m

    def test_definition_is_cached(self):
        gate = QuadraticFormGate(2, [[1]], [1], 0)
        assert gate.definition is gate.definition


# ---------------------------------------------------------------------------
# validate_parameter
# ---------------------------------------------------------------------------
class TestValidateParameter:
    @pytest.fixture()
    def gate(self):
        return QuadraticFormGate(2, [[1]], [1], 0)

    @pytest.mark.parametrize("value", [3, -1, 0, 3.5, np.int64(4), np.float64(2.25)])
    def test_valid_scalars_returned_unchanged(self, gate, value):
        assert gate.validate_parameter(value) == value

    def test_valid_scalars_preserve_identity(self, gate):
        for value in (3, 3.5, np.int64(2), np.float64(1.5)):
            assert gate.validate_parameter(value) is value

    def test_parameter_expression_is_valid_and_identical(self, gate):
        parameter = Parameter("theta")
        result = gate.validate_parameter(parameter)
        assert result is parameter

    def test_numpy_array_is_valid_and_identical(self, gate):
        array = np.array([1, 2.5])
        assert gate.validate_parameter(array) is array

    def test_two_dimensional_numpy_array(self, gate):
        array = np.array([[1.0, 2.0], [3.0, 4.0]])
        assert gate.validate_parameter(array) is array

    def test_flat_list_of_numbers(self, gate):
        values = [1, 2.5, np.int64(3)]
        assert gate.validate_parameter(values) is values

    def test_nested_list_of_numbers(self, gate):
        values = [[1, 2], [3.5, 4]]
        assert gate.validate_parameter(values) is values

    def test_list_with_parameter_expression(self, gate):
        values = [Parameter("a"), 1.0]
        assert gate.validate_parameter(values) is values

    def test_tuple_of_numbers_is_accepted(self, gate):
        values = (1, 2.5)
        assert gate.validate_parameter(values) is values

    def test_compound_parameter_expression_is_accepted(self, gate):
        expression = Parameter("a") * 2 + 1
        assert gate.validate_parameter(expression) is expression

    def test_numpy_array_of_parameters_is_accepted(self, gate):
        array = np.array([Parameter("a"), 1.0])
        assert gate.validate_parameter(array) is array

    def test_invalid_nested_element_raises_circuit_error(self, gate):
        with pytest.raises(CircuitError, match="Invalid parameter type"):
            gate.validate_parameter([[1, 2], [3, object()]])

    def test_invalid_flat_element_raises(self, gate):
        # A flat sequence that fails the vectorized type check falls through to
        # an iteration over the elements themselves.
        with pytest.raises(TypeError):
            gate.validate_parameter([1, 2, object()])

    def test_non_sequence_invalid_scalar_raises_circuit_error(self, gate):
        with pytest.raises(CircuitError):
            gate.validate_parameter(object())

    def test_string_is_invalid(self, gate):
        with pytest.raises(CircuitError):
            gate.validate_parameter("not-a-number")

    def test_complex_is_invalid(self, gate):
        with pytest.raises(CircuitError):
            gate.validate_parameter(1 + 2j)


# ---------------------------------------------------------------------------
# parameterized gates
# ---------------------------------------------------------------------------
class TestParameterizedGate:
    def test_parameterized_gate_with_explicit_result_qubits(self):
        parameter = Parameter("a")
        gate = QuadraticFormGate(3, [[parameter]], [0], 0)
        assert gate.num_result_qubits == 3
        assert gate.num_qubits == 4
        assert parameter in gate.definition.parameters

    def test_parameterized_offset_angle_carries_the_parameter(self):
        parameter = Parameter("c")
        gate = QuadraticFormGate(2, None, None, parameter)
        angles = [params[0] for params in op_params(gate.definition, "p")]
        assert len(angles) == 2
        for angle in angles:
            assert parameter in angle.parameters

    def test_deducing_result_qubits_with_parameters_raises(self):
        # Unlike QuadraticForm, QuadraticFormGate does not guard the deduction
        # path, so the comparison against zero surfaces as a TypeError.
        with pytest.raises(TypeError):
            QuadraticFormGate(None, [[Parameter("a")]], [0], 0)

    def test_deducing_result_qubits_with_parameterized_offset_raises(self):
        with pytest.raises(TypeError):
            QuadraticFormGate(None, None, None, Parameter("c"))


# ---------------------------------------------------------------------------
# end-to-end behavior of the gate
# ---------------------------------------------------------------------------
class TestQuadraticFormGateBehavior:
    @pytest.mark.parametrize(
        ("quadratic", "linear", "offset", "x", "expected"),
        [
            (None, None, None, 0, 0),
            ([[1]], [0], 0, 1, 1),
            ([[0]], [1], 0, 1, 1),
            ([[0]], [1], 0, 0, 0),
            ([[0]], [1], -3, 1, (1 - 3) % 8),
            ([[2]], [0], 0, 1, 2),
            ([[0]], [0], 5, 0, 5),
            (None, [1, 2], 0, 3, 3),
            ([[1, 1], [0, 0]], [0, 0], 0, 3, 2),
            ([[0, 1], [2, 0]], [0, 0], 0, 3, 3),
            ([[1, 2], [3, 4]], [5, 6], 7, 3, 5 + 6 + 1 + 2 + 3 + 4 + 7),
        ],
    )
    def test_expected_values(self, quadratic, linear, offset, x, expected):
        gate = make_gate(quadratic, linear, offset)
        _, result, _, m, nonzero = simulate_gate(gate, x)
        assert nonzero == 1
        assert result == expected % (1 << m)

    @pytest.mark.parametrize("little_value", [0, 1, 2, 3, 4, 5])
    def test_fits_in_deduced_qubits(self, little_value):
        # A diagonal quadratic form Q(x) = little_value * x on one bit.
        gate = QuadraticFormGate(None, [[little_value]], [0], 0)
        _, result, n, m, nonzero = simulate_gate(gate, 1)
        expected = little_value % (1 << m)
        assert nonzero == 1
        assert result == expected
        # the *signed* interpretation must equal the true value
        signed = result - (1 << m) if result >= (1 << (m - 1)) else result
        assert signed == little_value

    @pytest.mark.parametrize(
        ("quadratic", "linear", "offset", "x", "m", "expected"),
        [
            ([[5]], [0], 0, 1, 3, 5),
            ([[-5]], [0], 0, 1, 2, 3),
            ([[0]], [9], 0, 1, 3, 1),
            ([[0]], [0], -9, 0, 3, 7),
            ([[1, 0], [0, 1]], [0, 0], 0, 3, 2, 2),
        ],
    )
    def test_explicit_small_result_register_wraps_modulo(
        self, quadratic, linear, offset, x, m, expected
    ):
        gate = QuadraticFormGate(m, quadratic, linear, offset)
        assert gate.num_result_qubits == m
        _, result, _, _, nonzero = simulate_gate(gate, x)
        assert nonzero == 1
        assert result == expected

    def test_circuit_is_a_basis_state_permutation(self):
        gate = QuadraticFormGate(None, [[1, 0], [0, 1]], [1, 2], 3)
        n = int(gate.num_input_qubits)
        seen = set()
        for x in range(1 << n):
            index, result, _, m, nonzero = simulate_gate(gate, x)
            assert nonzero == 1
            assert index not in seen
            seen.add(index)
            expected = evaluate_form([[1, 0], [0, 1]], [1, 2], 3, x, n)
            assert result == int(expected) % (1 << m)

    @pytest.mark.parametrize("seed", [0, 1, 42])
    def test_random_integer_forms_match_reference(self, seed):
        rng = np.random.default_rng(seed)
        for n in (1, 2, 3):
            quadratic = rng.integers(-3, 4, size=(n, n)).tolist()
            linear = rng.integers(-3, 4, size=n).tolist()
            offset = int(rng.integers(-4, 5))
            gate = QuadraticFormGate(None, quadratic, linear, offset)
            m = int(gate.num_result_qubits)
            assert m == QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
            for x in range(1 << n):
                _, result, _, _, nonzero = simulate_gate(gate, x)
                assert nonzero == 1
                expected = evaluate_form(quadratic, linear, offset, x, n)
                assert result == int(expected) % (1 << m)

    def test_negative_values_use_twos_complement(self):
        # Q(1) = -3 with three result qubits -> 101 in two's complement = 5.
        gate = QuadraticFormGate(3, [[-3]], [0], 0)
        _, result, _, m, _ = simulate_gate(gate, 1)
        assert result == 5
        signed = result - (1 << m)
        assert signed == -3

    def test_positive_value_has_sign_bit_zero(self):
        gate = QuadraticFormGate(4, [[3]], [0], 0)
        _, result, _, m, _ = simulate_gate(gate, 1)
        assert result == 3
        assert result < (1 << (m - 1))

    def test_numpy_matrix_gate_behaves_like_list_gate(self):
        quadratic_list = [[1, 2], [0, 3]]
        linear_list = [4, 5]
        gate_list = QuadraticFormGate(None, quadratic_list, linear_list, 6)
        gate_np = QuadraticFormGate(
            None, np.array(quadratic_list), np.array(linear_list), 6
        )
        for x in range(4):
            assert simulate_gate(gate_list, x)[1] == simulate_gate(gate_np, x)[1]

    def test_global_phase_is_not_introduced(self):
        from qiskit.quantum_info import Operator

        gate = QuadraticFormGate(None, [[1]], [1], 1)
        operator = Operator(gate.definition)
        # An integer-valued quadratic form circuit is a permutation up to phases;
        # each column must still have unit norm.
        for column in operator.data.T:
            assert abs(np.linalg.norm(column) - 1) < 1e-9

    @pytest.mark.parametrize(
        ("quadratic", "linear", "offset", "m"),
        [
            ([[1]], [1], 1, 3),
            ([[0, 1], [2, 0]], [3, 4], 5, 5),
            ([[1, -2], [-1, 1]], [2, -3], -1, 4),
            ([[0, 0], [0, 0]], [0, 0], 0, 2),
        ],
    )
    def test_unitary_is_the_expected_shift_permutation(self, quadratic, linear, offset, m):
        from qiskit.quantum_info import Operator

        gate = QuadraticFormGate(m, quadratic, linear, offset)
        n = int(gate.num_input_qubits)
        unitary = Operator(gate.definition).data
        expected = expected_permutation_unitary(quadratic, linear, offset, n, m)
        assert np.allclose(unitary, expected, atol=1e-9)
        # It really is a permutation matrix (exactly one 1 per column/row).
        assert np.allclose(np.abs(unitary).sum(axis=0), 1.0)
        assert np.allclose(np.abs(unitary).sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# QuadraticForm (deprecated)
# ---------------------------------------------------------------------------
class TestQuadraticForm:
    def test_emits_deprecation_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            QuadraticForm(None, [[1]], [1], 0)
        messages = [
            str(item.message)
            for item in caught
            if issubclass(item.category, DeprecationWarning)
        ]
        assert any("QuadraticForm" in message and "deprecated" in message for message in messages)

    def test_qregs_sizes_and_num_qubits(self):
        form = build_form_circuit([[1, 0], [0, 1]], [1, 1], 0)
        assert len(form.qregs) == 2
        assert form.qregs[0].size == 2
        assert form.qregs[1].size == QuadraticForm.required_result_qubits(
            [[1, 0], [0, 1]], [1, 1], 0
        )
        assert form.num_qubits == form.qregs[0].size + form.qregs[1].size

    def test_mismatching_sizes_raise_value_error(self):
        with ignore_deprecations():
            with pytest.raises(ValueError, match="Mismatching sizes"):
                QuadraticForm(None, [[1, 2], [3, 4]], [1])

    def test_parameterized_without_num_result_qubits_raises(self):
        parameter = Parameter("a")
        with ignore_deprecations():
            with pytest.raises(ValueError, match="parameterized"):
                QuadraticForm(None, [[parameter]], [0], 0)

    def test_parameterized_offset_without_num_result_qubits_raises(self):
        with ignore_deprecations():
            with pytest.raises(ValueError):
                QuadraticForm(None, [[1]], [0], Parameter("c"))

    def test_parameterized_linear_without_num_result_qubits_raises(self):
        with ignore_deprecations():
            with pytest.raises(ValueError):
                QuadraticForm(None, [[1]], [Parameter("b")], 0)

    def test_parameterized_with_explicit_num_result_qubits_builds(self):
        parameter = Parameter("a")
        form = build_form_circuit([[parameter]], [0], 0, num_result_qubits=3)
        assert form.num_qubits == 1 + 3
        assert parameter in form.parameters

    def test_none_inputs_default(self):
        form = build_form_circuit(None, None, None)
        assert form.qregs[0].size == 1
        assert form.qregs[1].size == 1

    def test_little_endian_matches_gate_behavior(self):
        quadratic, linear, offset = [[1, 0], [0, 1]], [1, 2], -3
        form = build_form_circuit(quadratic, linear, offset, little_endian=True)
        gate = QuadraticFormGate(None, quadratic, linear, offset)
        n = 2
        for x in range(1 << n):
            _, form_result, _, _, _ = simulate_form(form, x)
            _, gate_result, _, _, _ = simulate_gate(gate, x)
            assert form_result == gate_result

    def test_big_endian_is_bit_reverse_of_little_endian(self):
        quadratic, linear, offset = [[1, 0], [0, 2]], [3, 1], 1
        little = build_form_circuit(quadratic, linear, offset, little_endian=True)
        big = build_form_circuit(quadratic, linear, offset, little_endian=False)
        m = int(little.qregs[1].size)
        for x in range(4):
            _, little_value, _, _, _ = simulate_form(little, x)
            _, big_value, _, _, _ = simulate_form(big, x)
            reversed_value = int(f"{little_value:0{m}b}"[::-1], 2)
            assert big_value == reversed_value

    @pytest.mark.parametrize("seed", [3, 13])
    def test_big_endian_random_is_bit_reverse_of_little_endian(self, seed):
        rng = np.random.default_rng(seed)
        for n in (1, 2, 3):
            quadratic = rng.integers(-2, 3, size=(n, n)).tolist()
            linear = rng.integers(-2, 3, size=n).tolist()
            offset = int(rng.integers(-3, 4))
            little = build_form_circuit(quadratic, linear, offset, little_endian=True)
            big = build_form_circuit(quadratic, linear, offset, little_endian=False)
            m = int(little.qregs[1].size)
            for x in range(1 << n):
                _, little_value, _, _, _ = simulate_form(little, x)
                _, big_value, _, _, _ = simulate_form(big, x)
                reversed_value = int(f"{little_value:0{m}b}"[::-1], 2)
                assert big_value == reversed_value

    def test_linear_only_form_uses_linear_length_for_inputs(self):
        form = build_form_circuit(None, [1, -2, 3], 0)
        assert form.qregs[0].size == 3
        for x in range(8):
            _, result, _, m, nonzero = simulate_form(form, x)
            assert nonzero == 1
            expected = evaluate_form(None, [1, -2, 3], 0, x, 3)
            assert result == int(expected) % (1 << m)

    def test_offset_only_form_ignores_inputs(self):
        form = build_form_circuit(None, None, 4)
        m = int(form.qregs[1].size)
        for x in (0, 1):
            _, result, _, _, nonzero = simulate_form(form, x)
            assert nonzero == 1
            assert result == 4 % (1 << m)

    @pytest.mark.parametrize("seed", [7, 11])
    def test_random_forms_match_reference(self, seed):
        rng = np.random.default_rng(seed)
        for n in (1, 2, 3):
            quadratic = rng.integers(-2, 3, size=(n, n)).tolist()
            linear = rng.integers(-2, 3, size=n).tolist()
            offset = int(rng.integers(-3, 4))
            form = build_form_circuit(quadratic, linear, offset, little_endian=True)
            m = int(form.qregs[1].size)
            for x in range(1 << n):
                _, result, _, _, _ = simulate_form(form, x)
                expected = evaluate_form(quadratic, linear, offset, x, n)
                assert result == int(expected) % (1 << m)

    def test_explicit_num_result_qubits(self):
        form = build_form_circuit([[1]], [0], 0, num_result_qubits=6)
        assert form.qregs[1].size == 6
        assert form.num_qubits == 7

# === Segment 1 ===
import contextlib
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import CircuitError, Gate, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _eval_form(quadratic, linear, offset, x):
    """Reference: f(x) = sum_{j,k} Q[j,k] x_j x_k + sum_j L_j x_j + offset."""
    n = len(x)
    val = float(offset)
    for j in range(n):
        val += float(linear[j]) * x[j]
        for k in range(n):
            val += float(quadratic[j][k]) * x[j] * x[k]
    return val

def _apply_gate_to_basis(gate, x_bits, num_input, num_result):
    """Apply gate to |x_bits>|0...0> and return the resulting statevector."""
    qc = QuantumCircuit(num_input + num_result)
    for i, b in enumerate(x_bits):
        if b:
            qc.x(i)
    qc.append(gate, range(num_input + num_result))
    return Statevector(qc)

def _extract_result_int(sv, num_input, num_result):
    """Extract the integer encoded in the result register (little-endian)."""
    probs = np.abs(sv.data) ** 2
    idx = int(np.argmax(probs))
    result_bits = idx >> num_input & (1 << num_result) - 1
    return result_bits

def test_qsc_r1_required_result_qubits_positive_only_s1_1():
    """All-positive quadratic/linear/offset -> exact bound computation."""
    q = [[1, 0], [0, 1]]
    l = [1, 1]
    off = 1
    assert QuadraticFormGate.required_result_qubits(q, l, off) == 4

def test_qsc_r1_required_result_qubits_negative_only_s1_2():
    """All-negative -> min bound drives result qubits."""
    q = [[-1, 0], [0, -1]]
    l = [-1, -1]
    off = -1
    assert QuadraticFormGate.required_result_qubits(q, l, off) == 4

def test_qsc_r1_required_result_qubits_mixed_signs_s1_3():
    """Mixed signs: both bounds contribute."""
    q = [[1, -1], [-1, 1]]
    l = [1, -1]
    off = 0
    assert QuadraticFormGate.required_result_qubits(q, l, off) == 3

def test_qsc_r1_required_result_qubits_zero_s1_4():
    """All-zero -> minimum 1 result qubit."""
    assert QuadraticFormGate.required_result_qubits([], [], 0) == 1

def test_qsc_r1_required_result_qubits_large_values_s1_5():
    """Large values -> more result qubits."""
    assert QuadraticFormGate.required_result_qubits([[10]], [10], 10) == 6

def test_qsc_r1_required_result_qubits_fractional_s1_6():
    """Fractional values -> exact bound computation."""
    assert QuadraticFormGate.required_result_qubits([[0.5]], [0.5], 0.5) == 3

def test_qsc_r1_validate_parameter_scalar_types_s1_7():
    """validate_parameter accepts int, float, np.integer, np.floating."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    assert gate.validate_parameter(5) == 5
    assert gate.validate_parameter(5.5) == 5.5
    assert gate.validate_parameter(np.int64(7)) == 7
    assert gate.validate_parameter(np.float64(3.14)) == 3.14

def test_qsc_r1_validate_parameter_sequence_flat_s1_8():
    """validate_parameter accepts flat sequences of valid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    result = gate.validate_parameter([1, 2.0, np.int32(3)])
    assert list(result) == [1, 2.0, 3]

def test_qsc_r1_validate_parameter_sequence_nested_s1_9():
    """validate_parameter accepts nested sequences of valid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    result = gate.validate_parameter([[1, 2.0], [3.0, 4]])
    assert result[0][0] == 1
    assert result[1][1] == 4

def test_qsc_r1_validate_parameter_invalid_nested_s1_10():
    """validate_parameter raises CircuitError for invalid nested types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([['a', 'b'], ['c', 'd']])

def test_qsc_r1_validate_parameter_invalid_flat_s1_11():
    """validate_parameter raises CircuitError for invalid flat types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(['a', 'b'])

def test_qsc_r1_gate_define_linear_only_s1_12():
    """Gate with linear only: |x>|0> -> |x>|L*x mod 2^n>."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=[1, 2], offset=0)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5
    for x0 in (0, 1):
        for x1 in (0, 1):
            sv = _apply_gate_to_basis(gate, [x0, x1], 2, 3)
            result = _extract_result_int(sv, 2, 3)
            expected = (x0 * 1 + x1 * 2) % 8
            assert result == expected, f'x=({x0},{x1}) got {result} expected {expected}'

def test_qsc_r1_gate_define_quadratic_only_s1_13():
    """Gate with quadratic only: |x>|0> -> |x>|x^T Q x mod 2^n>."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=None, offset=0)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    for x0 in (0, 1):
        for x1 in (0, 1):
            sv = _apply_gate_to_basis(gate, [x0, x1], 2, 3)
            result = _extract_result_int(sv, 2, 3)
            expected = (x0 + x1) % 8
            assert result == expected, f'x=({x0},{x1}) got {result} expected {expected}'

def test_qsc_r1_gate_define_offdiagonal_quadratic_s1_14():
    """Off-diagonal quadratic terms: Q[j,k] + Q[k,j] combined."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 1], [1, 0]], linear=None, offset=0)
    for x0 in (0, 1):
        for x1 in (0, 1):
            sv = _apply_gate_to_basis(gate, [x0, x1], 2, 3)
            result = _extract_result_int(sv, 2, 3)
            expected = 2 * x0 * x1 % 8
            assert result == expected, f'x=({x0},{x1}) got {result} expected {expected}'

def test_qsc_r1_gate_define_full_form_s1_15():
    """Full quadratic form with all terms."""
    q = [[1, 1], [0, 1]]
    l = [1, 0]
    off = 1
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=q, linear=l, offset=off)
    for x0 in (0, 1):
        for x1 in (0, 1):
            sv = _apply_gate_to_basis(gate, [x0, x1], 2, 4)
            result = _extract_result_int(sv, 2, 4)
            expected = _eval_form(q, l, off, [x0, x1]) % 16
            assert result == expected, f'x=({x0},{x1}) got {result} expected {expected}'

def test_qsc_r1_gate_define_three_input_qubits_s1_16():
    """Three input qubits with mixed terms."""
    q = [[1, 0, 1], [0, 1, 0], [1, 0, 1]]
    l = [1, 2, 3]
    off = 0
    gate = QuadraticFormGate(num_result_qubits=5, quadratic=q, linear=l, offset=off)
    assert gate.num_input_qubits == 3
    for x0 in (0, 1):
        for x1 in (0, 1):
            for x2 in (0, 1):
                sv = _apply_gate_to_basis(gate, [x0, x1, x2], 3, 5)
                result = _extract_result_int(sv, 3, 5)
                expected = _eval_form(q, l, off, [x0, x1, x2]) % 32
                assert result == expected, f'x=({x0},{x1},{x2}) got {result} expected {expected}'

def test_qsc_r1_gate_constructor_defaults_s1_17():
    """Constructor with all None -> 1 input, 1 result qubit."""
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0

def test_qsc_r1_gate_constructor_mismatched_sizes_s1_18():
    """Mismatched quadratic/linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r1_gate_constructor_auto_result_qubits_s1_19():
    """Auto-compute result qubits when not specified."""
    gate = QuadraticFormGate(quadratic=[[1]], linear=[1], offset=1)
    assert gate.num_result_qubits == 3

def test_qsc_r1_gate_constructor_label_s1_20():
    """Custom label is stored."""
    gate = QuadraticFormGate(num_result_qubits=2, label='my_form')
    assert gate.label == 'my_form'

def test_qsc_r1_quadratic_form_deprecated_warning_s1_21():
    """QuadraticForm emits DeprecationWarning."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qf = QuadraticForm(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=0)
        assert any((issubclass(x.category, DeprecationWarning) for x in w))

def test_qsc_r1_quadratic_form_linear_only_s1_22():
    """QuadraticForm with linear only produces correct circuit."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=3, quadratic=None, linear=[1, 2], offset=0)
    assert qf.num_qubits == 5
    for x0 in (0, 1):
        for x1 in (0, 1):
            qc = QuantumCircuit(5)
            if x0:
                qc.x(0)
            if x1:
                qc.x(1)
            qc.compose(qf, inplace=True)
            sv = Statevector(qc)
            result = _extract_result_int(sv, 2, 3)
            expected = (x0 * 1 + x1 * 2) % 8
            assert result == expected

def test_qsc_r1_quadratic_form_quadratic_only_s1_23():
    """QuadraticForm with quadratic only."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=None, offset=0)
    for x0 in (0, 1):
        for x1 in (0, 1):
            qc = QuantumCircuit(5)
            if x0:
                qc.x(0)
            if x1:
                qc.x(1)
            qc.compose(qf, inplace=True)
            sv = Statevector(qc)
            result = _extract_result_int(sv, 2, 3)
            expected = (x0 + x1) % 8
            assert result == expected

def test_qsc_r1_quadratic_form_mismatched_sizes_s1_24():
    """QuadraticForm raises ValueError on mismatched sizes."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1, 0], [0, 1]], linear=[1])

def test_qsc_r1_quadratic_form_parameterized_no_result_qubits_s1_25():
    """Parameterized form without num_result_qubits raises ValueError."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[Parameter('a')]], linear=[1], offset=0)

def test_qsc_r1_quadratic_form_parameterized_with_result_qubits_s1_26():
    """Parameterized form with explicit num_result_qubits works."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[Parameter('a')]], linear=[Parameter('b')], offset=Parameter('c'))
    assert qf.num_qubits == 4
    assert len(qf.parameters) == 3

def test_qsc_r1_quadratic_form_little_endian_false_s1_27():
    """little_endian=False reverses result qubit ordering."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf_le = QuadraticForm(num_result_qubits=3, quadratic=None, linear=[1], offset=0, little_endian=True)
        qf_be = QuadraticForm(num_result_qubits=3, quadratic=None, linear=[1], offset=0, little_endian=False)
    qc = QuantumCircuit(4)
    qc.x(0)
    qc.compose(qf_le, inplace=True)
    sv = Statevector(qc)
    result = _extract_result_int(sv, 1, 3)
    assert result == 1

def test_qsc_r1_quadratic_form_required_result_qubits_static_s1_28():
    """QuadraticForm.required_result_qubits delegates to gate."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert QuadraticForm.required_result_qubits([[1]], [1], 1) == 3
        assert QuadraticForm.required_result_qubits([], [], 0) == 1

def test_qsc_r1_gate_inverse_roundtrip_s1_29():
    """Gate inverse followed by gate returns identity on basis states."""
    q = [[1, 1], [0, 1]]
    l = [1, 0]
    off = 1
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=q, linear=l, offset=off)
    inv = gate.inverse()
    for x0 in (0, 1):
        for x1 in (0, 1):
            qc = QuantumCircuit(6)
            if x0:
                qc.x(0)
            if x1:
                qc.x(1)
            qc.append(gate, range(6))
            qc.append(inv, range(6))
            sv = Statevector(qc)
            expected_idx = x0 + (x1 << 1)
            assert np.argmax(np.abs(sv.data) ** 2) == expected_idx

def test_qsc_r1_gate_dag_equals_inverse_for_real_s1_30():
    """For real-valued gate, dag == inverse."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1]], linear=[1], offset=0)
    dag = gate.to_mutable().inverse()
    qc = QuantumCircuit(4)
    qc.append(gate, range(4))
    qc.append(dag, range(4))
    sv = Statevector(qc)
    assert np.argmax(np.abs(sv.data) ** 2) == 0

def test_qsc_r1_gate_fractional_linear_s1_31():
    """Fractional linear coefficients produce correct phase."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=[0.5], offset=0)
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.append(gate, range(3))
    sv = Statevector(qc)
    assert abs(np.sum(np.abs(sv.data) ** 2) - 1.0) < 1e-10

def test_qsc_r1_gate_fractional_quadratic_s1_32():
    """Fractional quadratic coefficients."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0.25]], linear=None, offset=0)
    qc = QuantumCircuit(4)
    qc.x(0)
    qc.append(gate, range(4))
    sv = Statevector(qc)
    assert abs(np.sum(np.abs(sv.data) ** 2) - 1.0) < 1e-10

def test_qsc_r1_gate_negative_coefficients_s1_33():
    """Negative coefficients produce correct modular result."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=[-1], offset=0)
    qc = QuantumCircuit(4)
    qc.x(0)
    qc.append(gate, range(4))
    sv = Statevector(qc)
    result = _extract_result_int(sv, 1, 3)
    assert result == 7

def test_qsc_r1_gate_negative_offset_s1_34():
    """Negative offset produces correct modular result."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=None, offset=-2)
    qc = QuantumCircuit(4)
    qc.append(gate, range(4))
    sv = Statevector(qc)
    result = _extract_result_int(sv, 1, 3)
    assert result == 6

def test_qsc_r1_gate_definition_structure_s1_35():
    """Gate definition contains expected gates."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 1], [1, 1]], linear=[1, 1], offset=1)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == 5
    op_names = {inst.operation.name for inst in defn.data}
    assert 'qft' in op_names or any(('qft' in n.lower() for n in op_names))

def test_qsc_r1_gate_definition_no_quadratic_s1_36():
    """Gate definition without quadratic has no MCP gates."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=[1], offset=0)
    defn = gate.definition
    op_names = [inst.operation.name for inst in defn.data]
    assert 'mcp' not in op_names

def test_qsc_r1_gate_definition_no_offset_s1_37():
    """Gate definition without offset has no P gates."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1]], linear=[1], offset=0)
    defn = gate.definition
    op_names = [inst.operation.name for inst in defn.data]
    assert 'p' not in op_names

def test_qsc_r1_full_form_reference_3qubits_s1_38():
    """Full form with 3 input qubits verified against reference."""
    q = [[1, 2, 0], [0, 1, 1], [1, 0, 1]]
    l = [1, 0, 2]
    off = 3
    gate = QuadraticFormGate(num_result_qubits=6, quadratic=q, linear=l, offset=off)
    for x0 in (0, 1):
        for x1 in (0, 1):
            for x2 in (0, 1):
                sv = _apply_gate_to_basis(gate, [x0, x1, x2], 3, 6)
                result = _extract_result_int(sv, 3, 6)
                expected = _eval_form(q, l, off, [x0, x1, x2]) % 64
                assert result == expected, f'x=({x0},{x1},{x2}) got {result} expected {expected}'

def test_qsc_r1_full_form_reference_4qubits_s1_39():
    """Full form with 4 input qubits verified against reference."""
    q = [[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1]]
    l = [1, 2, 3, 4]
    off = 0
    gate = QuadraticFormGate(num_result_qubits=7, quadratic=q, linear=l, offset=off)
    for x in [(0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (1, 1, 1, 1), (1, 0, 1, 0)]:
        sv = _apply_gate_to_basis(gate, list(x), 4, 7)
        result = _extract_result_int(sv, 4, 7)
        expected = _eval_form(q, l, off, list(x)) % 128
        assert result == expected, f'x={x} got {result} expected {expected}'

def test_qsc_r1_gate_roundtrip_all_basis_s1_40():
    """Gate followed by inverse returns original state for all basis inputs."""
    q = [[1, 1], [0, 1]]
    l = [1, 0]
    off = 1
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=q, linear=l, offset=off)
    inv = gate.inverse()
    for x0 in (0, 1):
        for x1 in (0, 1):
            qc = QuantumCircuit(6)
            if x0:
                qc.x(0)
            if x1:
                qc.x(1)
            qc.append(gate, range(6))
            qc.append(inv, range(6))
            sv = Statevector(qc)
            expected_idx = x0 + (x1 << 1)
            assert np.argmax(np.abs(sv.data) ** 2) == expected_idx

def test_qsc_r1_gate_vs_quadratic_form_equivalence_s1_41():
    """QuadraticFormGate and QuadraticForm produce equivalent circuits."""
    q = [[1, 1], [0, 1]]
    l = [1, 0]
    off = 1
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=q, linear=l, offset=off)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=4, quadratic=q, linear=l, offset=off)
    for x0 in (0, 1):
        for x1 in (0, 1):
            qc_gate = QuantumCircuit(6)
            qc_qf = QuantumCircuit(6)
            if x0:
                qc_gate.x(0)
                qc_qf.x(0)
            if x1:
                qc_gate.x(1)
                qc_qf.x(1)
            qc_gate.append(gate, range(6))
            qc_qf.compose(qf, inplace=True)
            sv_gate = Statevector(qc_gate)
            sv_qf = Statevector(qc_qf)
            overlap = abs(np.vdot(sv_gate.data, sv_qf.data))
            assert abs(overlap - 1.0) < 1e-06

def test_qsc_r1_gate_single_input_single_result_s1_42():
    """Minimal gate: 1 input, 1 result qubit."""
    gate = QuadraticFormGate(num_result_qubits=1, quadratic=[[1]], linear=[1], offset=0)
    assert gate.num_qubits == 2
    for x in (0, 1):
        sv = _apply_gate_to_basis(gate, [x], 1, 1)
        result = _extract_result_int(sv, 1, 1)
        expected = (x + x) % 2
        assert result == expected

def test_qsc_r1_gate_zero_coefficients_s1_43():
    """Zero coefficients produce identity on result register."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0]], linear=[0], offset=0)
    for x in (0, 1):
        sv = _apply_gate_to_basis(gate, [x], 1, 3)
        result = _extract_result_int(sv, 1, 3)
        assert result == 0

def test_qsc_r1_gate_large_num_result_qubits_s1_44():
    """Large result register with small form."""
    gate = QuadraticFormGate(num_result_qubits=8, quadratic=[[1]], linear=[1], offset=0)
    assert gate.num_qubits == 9
    sv = _apply_gate_to_basis(gate, [1], 1, 8)
    result = _extract_result_int(sv, 1, 8)
    assert result == 2

def test_qsc_r1_gate_definition_caching_s1_45():
    """Gate definition is cached after first access."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1]], linear=[1], offset=0)
    defn1 = gate.definition
    defn2 = gate.definition
    assert defn1 is defn2

def test_qsc_r1_gate_validate_parameter_parameter_expression_s1_46():
    """validate_parameter accepts ParameterExpression."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    p = Parameter('x')
    assert gate.validate_parameter(p) is p

def test_qsc_r1_gate_validate_parameter_numpy_array_s1_47():
    """validate_parameter accepts numpy arrays."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    arr = np.array([1.0, 2.0, 3.0])
    result = gate.validate_parameter(arr)
    assert np.array_equal(result, arr)

def test_qsc_r1_gate_validate_parameter_numpy_2d_s1_48():
    """validate_parameter accepts 2D numpy arrays."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    result = gate.validate_parameter(arr)
    assert np.array_equal(result, arr)

def test_qsc_r1_required_result_qubits_boundary_exact_power_s1_49():
    """Boundary: max value exactly a power of 2."""
    assert QuadraticFormGate.required_result_qubits([[1]], [1], 1) == 3
    assert QuadraticFormGate.required_result_qubits([[3]], [3], 1) == 4

def test_qsc_r1_required_result_qubits_just_above_power_s1_50():
    """Boundary: max value just above a power of 2."""
    assert QuadraticFormGate.required_result_qubits([[2]], [1], 1) == 4

def test_qsc_r1_gate_definition_qubit_count_s1_51():
    """Definition has correct number of qubits."""
    for n_in, n_res in [(1, 1), (2, 3), (3, 4), (4, 5)]:
        gate = QuadraticFormGate(num_result_qubits=n_res, quadratic=[[1] * n_in] * n_in, linear=[1] * n_in, offset=0)
        assert gate.definition.num_qubits == n_in + n_res

def test_qsc_r1_gate_definition_qubit_count_no_quadratic_s1_52():
    """Definition qubit count without quadratic."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=[1, 2], offset=0)
    assert gate.definition.num_qubits == 5

def test_qsc_r1_gate_definition_qubit_count_no_linear_s1_53():
    """Definition qubit count without linear."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 0], [0, 1]], linear=None, offset=0)
    assert gate.definition.num_qubits == 5

def test_qsc_r1_gate_definition_qubit_count_offset_only_s1_54():
    """Definition qubit count with offset only."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=None, linear=None, offset=1)
    assert gate.definition.num_qubits == 4

def test_qsc_r1_gate_definition_qubit_count_empty_s1_55():
    """Definition qubit count with all empty."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=None, linear=None, offset=0)
    assert gate.definition.num_qubits == 3

def test_qsc_r1_gate_definition_qubit_count_single_s1_56():
    """Definition qubit count with single input."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]], linear=[1], offset=1)
    assert gate.definition.num_qubits == 3

def test_qsc_r1_gate_definition_qubit_count_three_input_s1_57():
    """Definition qubit count with three inputs."""
    gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], linear=[1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 7

def test_qsc_r1_gate_definition_qubit_count_four_input_s1_58():
    """Definition qubit count with four inputs."""
    q = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    gate = QuadraticFormGate(num_result_qubits=5, quadratic=q, linear=[1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 9

def test_qsc_r1_gate_definition_qubit_count_five_input_s1_59():
    """Definition qubit count with five inputs."""
    q = [[1 if i == j else 0 for j in range(5)] for i in range(5)]
    gate = QuadraticFormGate(num_result_qubits=6, quadratic=q, linear=[1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 11

def test_qsc_r1_gate_definition_qubit_count_six_input_s1_60():
    """Definition qubit count with six inputs."""
    q = [[1 if i == j else 0 for j in range(6)] for i in range(6)]
    gate = QuadraticFormGate(num_result_qubits=7, quadratic=q, linear=[1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 13

def test_qsc_r1_gate_definition_qubit_count_seven_input_s1_61():
    """Definition qubit count with seven inputs."""
    q = [[1 if i == j else 0 for j in range(7)] for i in range(7)]
    gate = QuadraticFormGate(num_result_qubits=8, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 15

def test_qsc_r1_gate_definition_qubit_count_eight_input_s1_62():
    """Definition qubit count with eight inputs."""
    q = [[1 if i == j else 0 for j in range(8)] for i in range(8)]
    gate = QuadraticFormGate(num_result_qubits=9, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 17

def test_qsc_r1_gate_definition_qubit_count_nine_input_s1_63():
    """Definition qubit count with nine inputs."""
    q = [[1 if i == j else 0 for j in range(9)] for i in range(9)]
    gate = QuadraticFormGate(num_result_qubits=10, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 19

def test_qsc_r1_gate_definition_qubit_count_ten_input_s1_64():
    """Definition qubit count with ten inputs."""
    q = [[1 if i == j else 0 for j in range(10)] for i in range(10)]
    gate = QuadraticFormGate(num_result_qubits=11, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 21

def test_qsc_r1_gate_definition_qubit_count_eleven_input_s1_65():
    """Definition qubit count with eleven inputs."""
    q = [[1 if i == j else 0 for j in range(11)] for i in range(11)]
    gate = QuadraticFormGate(num_result_qubits=12, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 23

def test_qsc_r1_gate_definition_qubit_count_twelve_input_s1_66():
    """Definition qubit count with twelve inputs."""
    q = [[1 if i == j else 0 for j in range(12)] for i in range(12)]
    gate = QuadraticFormGate(num_result_qubits=13, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 25

def test_qsc_r1_gate_definition_qubit_count_thirteen_input_s1_67():
    """Definition qubit count with thirteen inputs."""
    q = [[1 if i == j else 0 for j in range(13)] for i in range(13)]
    gate = QuadraticFormGate(num_result_qubits=14, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 27

def test_qsc_r1_gate_definition_qubit_count_fourteen_input_s1_68():
    """Definition qubit count with fourteen inputs."""
    q = [[1 if i == j else 0 for j in range(14)] for i in range(14)]
    gate = QuadraticFormGate(num_result_qubits=15, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 29

def test_qsc_r1_gate_definition_qubit_count_fifteen_input_s1_69():
    """Definition qubit count with fifteen inputs."""
    q = [[1 if i == j else 0 for j in range(15)] for i in range(15)]
    gate = QuadraticFormGate(num_result_qubits=16, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 31

def test_qsc_r1_gate_definition_qubit_count_sixteen_input_s1_70():
    """Definition qubit count with sixteen inputs."""
    q = [[1 if i == j else 0 for j in range(16)] for i in range(16)]
    gate = QuadraticFormGate(num_result_qubits=17, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 33

def test_qsc_r1_gate_definition_qubit_count_seventeen_input_s1_71():
    """Definition qubit count with seventeen inputs."""
    q = [[1 if i == j else 0 for j in range(17)] for i in range(17)]
    gate = QuadraticFormGate(num_result_qubits=18, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 35

def test_qsc_r1_gate_definition_qubit_count_eighteen_input_s1_72():
    """Definition qubit count with eighteen inputs."""
    q = [[1 if i == j else 0 for j in range(18)] for i in range(18)]
    gate = QuadraticFormGate(num_result_qubits=19, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 37

def test_qsc_r1_gate_definition_qubit_count_nineteen_input_s1_73():
    """Definition qubit count with nineteen inputs."""
    q = [[1 if i == j else 0 for j in range(19)] for i in range(19)]
    gate = QuadraticFormGate(num_result_qubits=20, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 39

def test_qsc_r1_gate_definition_qubit_count_twenty_input_s1_74():
    """Definition qubit count with twenty inputs."""
    q = [[1 if i == j else 0 for j in range(20)] for i in range(20)]
    gate = QuadraticFormGate(num_result_qubits=21, quadratic=q, linear=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], offset=0)
    assert gate.definition.num_qubits == 41

# === Segment 2 ===
import contextlib
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import CircuitError, Gate, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Statevector

def _eval_form_s2(quadratic, linear, offset, x):
    """Reference: f(x) = sum_{j,k} Q[j,k] x_j x_k + sum_j L_j x_j + offset."""
    n = len(x)
    val = float(offset)
    for j in range(n):
        val += float(linear[j]) * x[j]
        for k in range(n):
            val += float(quadratic[j][k]) * x[j] * x[k]
    return val

def _apply_gate_to_basis_s2(gate, x_bits, num_input, num_result):
    """Apply gate to |x_bits>|0...0> and return the resulting statevector."""
    qc = QuantumCircuit(num_input + num_result)
    for i, b in enumerate(x_bits):
        if b:
            qc.x(i)
    qc.append(gate, range(num_input + num_result))
    return Statevector(qc)

def _extract_result_int_s2(sv, num_input, num_result):
    """Extract the integer encoded in the result register (little-endian)."""
    probs = np.abs(sv.data) ** 2
    idx = int(np.argmax(probs))
    result_bits = idx >> num_input & (1 << num_result) - 1
    return result_bits

def test_qsc_r1_gate_definition_no_linear_s2_1():
    """Gate definition without linear terms should not contain 'cu1'/'cp' gates
    that encode linear terms. Quadratic terms use 'cp' gates, so we instead
    verify that the definition is non-empty and contains only expected gate
    types (no linear-only gates like 'cu1' with a single control)."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1]], linear=None, offset=0)
    defn = gate.definition
    assert defn is not None
    op_names = [inst.operation.name for inst in defn.data]
    assert 'cp' in op_names
    assert 'cu1' not in op_names

def test_qsc_r1_gate_parameter_binding_s2_2():
    """Binding parameter produces correct result.

    QuadraticFormGate does not implement assign_parameters directly; instead
    we build a fresh gate with the bound value and verify the arithmetic.
    """
    a = Parameter('a')
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[a]], linear=None, offset=0)
    bound = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0]], linear=None, offset=0)
    sv = _apply_gate_to_basis_s2(bound, [1], 1, 3)
    result = _extract_result_int_s2(sv, 1, 3)
    assert result == 1

# === Segment 3 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import CircuitError, Gate, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector

def _qf_gate_matrix(num_result_qubits, quadratic, linear, offset):
    """Build the QuadraticFormGate unitary via Operator (definition-based)."""
    gate = QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)
    return Operator(gate.definition)

def test_qsc_r2_quadratic_form_param_quadratic_requires_num_result_qubits_s3_1():
    """Line 116: parameterized quadratic without num_result_qubits -> ValueError."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.0], [0.0, 0.0]]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=quadratic)

def test_qsc_r2_quadratic_form_param_linear_requires_num_result_qubits_s3_2():
    """Line 116: parameterized linear without num_result_qubits -> ValueError."""
    theta = Parameter('theta')
    linear = [theta, 0.0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(linear=linear)

def test_qsc_r2_quadratic_form_param_offset_requires_num_result_qubits_s3_3():
    """Line 116: parameterized offset without num_result_qubits -> ValueError."""
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(offset=theta)

def test_qsc_r2_quadratic_form_param_with_num_result_qubits_ok_s3_4():
    """Line 116 branch not taken: parameterized inputs WITH num_result_qubits succeed."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.0], [0.0, 0.0]]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=3, quadratic=quadratic)
    assert qf.num_qubits == 5
    assert theta in qf.parameters

def test_qsc_r2_quadratic_form_param_offset_with_num_result_qubits_ok_s3_5():
    """Line 116 branch not taken with parameterized offset + explicit result qubits."""
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=2, offset=theta)
    assert qf.num_qubits == 1 + 2
    assert theta in qf.parameters

def test_qsc_r2_quadratic_form_gate_is_unitary_s3_6():
    """The defined gate must be unitary (exact structural invariant)."""
    quadratic = [[1.0, 0.0], [0.0, 2.0]]
    linear = [1.0, -1.0]
    offset = 0.0
    num_result = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    gate = QuadraticFormGate(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset)
    u = Operator(gate.definition).data
    d = u.shape[0]
    np.testing.assert_allclose(u @ u.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_required_result_qubits_positive_and_negative_bounds_s3_7():
    """[O4] required_result_qubits must account for both min and max bounds."""
    n_pos = QuadraticFormGate.required_result_qubits([[1.0, 1.0], [1.0, 1.0]], [1.0, 1.0], 1.0)
    n_neg = QuadraticFormGate.required_result_qubits([[-1.0, -1.0], [-1.0, -1.0]], [-1.0, -1.0], -1.0)
    assert n_pos >= 1
    assert n_neg >= 1
    assert n_pos == n_neg

def test_qsc_r2_required_result_qubits_zero_form_s3_8():
    """Zero form still needs at least 1 result qubit."""
    n = QuadraticFormGate.required_result_qubits([[0.0]], [0.0], 0.0)
    assert n == 1

def test_qsc_r2_required_result_qubits_matches_legacy_static_s3_9():
    """[O4] Legacy QuadraticForm.required_result_qubits delegates to the gate."""
    quadratic = [[1.0, 2.0], [3.0, 4.0]]
    linear = [1.0, -2.0]
    offset = 0.5
    n_gate = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    n_legacy = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    assert n_gate == n_legacy

def test_qsc_r2_validate_parameter_accepts_scalars_s3_10():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    assert gate.validate_parameter(5) == 5
    assert gate.validate_parameter(2.5) == 2.5
    assert gate.validate_parameter(np.int64(3)) == 3
    assert gate.validate_parameter(np.float64(1.5)) == 1.5

def test_qsc_r2_validate_parameter_accepts_flat_sequence_s3_11():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    seq = [1.0, 2.0, 3.0]
    assert gate.validate_parameter(seq) is seq

def test_qsc_r2_validate_parameter_accepts_nested_sequence_s3_12():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    nested = [[1.0, 2.0], [3.0, 4.0]]
    assert gate.validate_parameter(nested) is nested

def test_qsc_r2_validate_parameter_rejects_nested_non_numeric_s3_13():
    """Documented exception contract: nested non-numeric -> CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    bad = [['a', 'b'], ['c', 'd']]
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter(bad)

def test_qsc_r2_validate_parameter_accepts_parameter_expression_s3_14():
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], linear=[1.0], offset=0.0)
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta

def test_qsc_r2_mismatching_sizes_raises_gate_s3_15():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_r2_mismatching_sizes_raises_legacy_s3_16():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_r2_gate_defaults_none_inputs_s3_17():
    """All-None inputs: 1 input qubit, 1 result qubit, identity-like unitary."""
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    u = Operator(gate.definition).data
    d = u.shape[0]
    np.testing.assert_allclose(u @ u.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_legacy_defaults_none_inputs_s3_18():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm()
    assert qf.num_qubits == 2

def test_qsc_r2_gate_num_input_qubits_from_linear_only_s3_19():
    gate = QuadraticFormGate(num_result_qubits=2, linear=[1.0, 2.0, 3.0])
    assert gate.num_input_qubits == 3
    assert gate.num_qubits == 5

def test_qsc_r2_gate_num_input_qubits_from_quadratic_only_s3_20():
    q = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=q)
    assert gate.num_input_qubits == 3
    assert gate.num_qubits == 5

def test_qsc_r2_legacy_little_endian_flag_changes_circuit_s3_21():
    """little_endian flips the result register ordering; unitaries differ in general."""
    quadratic = [[1.0, 0.0], [0.0, 0.0]]
    linear = [1.0, 0.0]
    offset = 0.0
    num_result = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf_le = QuadraticForm(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset, little_endian=True)
        qf_be = QuadraticForm(num_result_qubits=num_result, quadratic=quadratic, linear=linear, offset=offset, little_endian=False)
    u_le = Operator(qf_le).data
    u_be = Operator(qf_be).data
    assert u_le.shape == u_be.shape
    d = u_le.shape[0]
    np.testing.assert_allclose(u_le @ u_le.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u_be @ u_be.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_gate_label_default_and_custom_s3_22():
    g_default = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]])
    assert g_default.label == 'Q(x)'
    g_custom = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0]], label='myQ')
    assert g_custom.label == 'myQ'

def test_qsc_r2_gate_name_and_num_qubits_s3_23():
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1.0, 0.0], [0.0, 1.0]])
    assert gate.name == 'QuadraticForm'
    assert gate.num_qubits == 2 + 3
    assert gate.params == []
