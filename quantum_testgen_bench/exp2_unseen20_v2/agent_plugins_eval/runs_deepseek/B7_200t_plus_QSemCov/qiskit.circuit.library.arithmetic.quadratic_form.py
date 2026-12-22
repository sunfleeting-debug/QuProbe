from __future__ import annotations

# === Segment 0 ===
"""Tests for qiskit.circuit.library.arithmetic.quadratic_form."""


import math
import warnings

import numpy as np
import pytest

from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import (
    QuadraticForm,
    QuadraticFormGate,
)
from qiskit.quantum_info import Operator, Statevector


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_form(*, num_result_qubits=None, quadratic=None, linear=None, offset=None):
    """Instantiate a QuadraticForm while silencing its deprecation warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return QuadraticForm(
            num_result_qubits=num_result_qubits,
            quadratic=quadratic,
            linear=linear,
            offset=offset,
        )


def evaluate_form(quadratic, linear, offset, x_bits):
    """Evaluate x^T A x + x^T b + c for a binary vector x."""
    n = len(x_bits)
    quadratic = quadratic if quadratic is not None else []
    linear = linear if linear is not None else []
    offset = offset if offset is not None else 0

    value = offset
    for j in range(n):
        coeff = (linear[j] if j < len(linear) else 0) + (
            quadratic[j][j] if j < len(quadratic) else 0
        )
        value += coeff * x_bits[j]
    for j in range(n):
        for k in range(j + 1, n):
            if j < len(quadratic) and k < len(quadratic):
                value += (quadratic[j][k] + quadratic[k][j]) * x_bits[j] * x_bits[k]
    return value


def output_index_for_input(operator_matrix, input_index):
    """Return index of the dominant output state for a given computational basis input."""
    column = operator_matrix[:, input_index]
    return int(np.argmax(np.abs(column)))


# ---------------------------------------------------------------------------
# required_result_qubits
# ---------------------------------------------------------------------------


class TestRequiredResultQubits:
    def test_empty_form_needs_one_qubit(self):
        assert QuadraticFormGate.required_result_qubits([], [], 0) == 1

    @pytest.mark.parametrize(
        ("quadratic", "linear", "offset", "expected"),
        [
            ([[0.5]], [], 0, 2),
            ([[1.0]], [], 0, 2),
            ([[1.5]], [], 0, 3),
            ([[4]], [], 0, 4),
            ([], [2], 0, 3),
            ([], [-2], 0, 2),
            ([], [], 2, 3),
            ([], [], 3, 3),
            ([], [], -2, 2),
            ([], [], -3, 3),
            ([[1, 1], [0, 1]], [2, 0], -1, 4),
            ([[1, 0], [0, -2]], [1, 0], -4, 4),
        ],
    )
    def test_known_values(self, quadratic, linear, offset, expected):
        assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected

    def test_required_qubits_is_static_and_does_not_need_instance(self):
        assert callable(QuadraticFormGate.required_result_qubits)
        assert callable(QuadraticForm.required_result_qubits)

    def test_quadratic_form_delegates_to_gate(self):
        args = ([[1, 2], [3, 4]], [1, 2], 3)
        assert QuadraticForm.required_result_qubits(*args) == QuadraticFormGate.required_result_qubits(
            *args
        )

    def test_larger_magnitude_requires_at_least_as_many_qubits(self):
        q_small = QuadraticFormGate.required_result_qubits([[2]], [], 0)
        q_large = QuadraticFormGate.required_result_qubits([[9]], [], 0)
        assert q_large >= q_small

    def test_bounds_count_all_entries_including_both_triangles(self):
        # positive entries: 1 + 1, positive linear: 2 -> max bound 4 -> ceil(log2(5)) = 3 bits
        # plus 1 sign bit => 4
        qubits = QuadraticFormGate.required_result_qubits([[1, 1], [1, 1]], [2, 0], 0)
        max_val = 4
        expected = 1 + math.ceil(math.log2(max_val + 1))
        assert qubits == expected


# ---------------------------------------------------------------------------
# QuadraticFormGate construction and attributes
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
        assert gate.label == "Q(x)"
        assert gate.name == "QuadraticForm"

    def test_none_inputs_are_normalized(self):
        gate = QuadraticFormGate(num_result_qubits=3)
        assert gate.quadratic == []
        assert gate.linear == []
        assert gate.offset == 0

    def test_num_input_qubits_is_max_of_lengths_and_one(self):
        assert QuadraticFormGate(num_result_qubits=2).num_input_qubits == 1
        assert QuadraticFormGate(num_result_qubits=2, linear=[1, 2, 3]).num_input_qubits == 3
        assert QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]]).num_input_qubits == 2
        assert (
            QuadraticFormGate(
                num_result_qubits=2, quadratic=[[0], [0], [0]], linear=[0, 0, 0]
            ).num_input_qubits
            == 3
        )

    def test_num_qubits_is_input_plus_result(self):
        gate = QuadraticFormGate(num_result_qubits=4, linear=[1, 2])
        assert gate.num_qubits == 2 + 4

    def test_result_qubits_deduced_when_omitted(self):
        gate = QuadraticFormGate(quadratic=[[1, 0], [0, -2]], linear=[1, 0], offset=-4)
        assert gate.num_result_qubits == QuadraticFormGate.required_result_qubits(
            [[1, 0], [0, -2]], [1, 0], -4
        )
        assert gate.num_result_qubits == 4

    def test_explicit_num_result_qubits_is_kept(self):
        gate = QuadraticFormGate(num_result_qubits=7, linear=[1])
        assert gate.num_result_qubits == 7

    def test_coefficients_are_stored(self):
        quadratic = [[1, 2], [3, 4]]
        linear = [5, 6]
        offset = -2
        gate = QuadraticFormGate(
            num_result_qubits=5, quadratic=quadratic, linear=linear, offset=offset
        )
        assert gate.quadratic == quadratic
        assert gate.linear == linear
        assert gate.offset == offset

    def test_custom_label(self):
        gate = QuadraticFormGate(num_result_qubits=2, label="my-form")
        assert gate.label == "my-form"

    def test_float_coefficients(self):
        gate = QuadraticFormGate(quadratic=[[0.5]], linear=[-1.5], offset=0.25)
        assert gate.num_qubits == 1 + gate.num_result_qubits
        assert gate.quadratic == [[0.5]]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"quadratic": [[1]], "linear": [1, 2]},
            {"quadratic": [[1, 2], [3, 4]], "linear": [1]},
            {"quadratic": [[1]], "linear": []},
        ],
    )
    def test_mismatching_sizes_raise(self, kwargs):
        with pytest.raises(ValueError, match="Mismatching sizes"):
            QuadraticFormGate(**kwargs)

    def test_zero_result_qubits_allowed(self):
        gate = QuadraticFormGate(num_result_qubits=0)
        assert gate.num_result_qubits == 0
        assert gate.num_input_qubits == 1
        assert gate.num_qubits == 1


# ---------------------------------------------------------------------------
# QuadraticFormGate definition
# ---------------------------------------------------------------------------


class TestQuadraticFormGateDefinition:
    def test_empty_gate_definition_is_qft_and_inverse(self):
        gate = QuadraticFormGate(num_result_qubits=2)
        ops = gate.definition.count_ops()
        assert list(ops) == ["qft", "qft_dg"]
        assert ops["qft"] == 1 and ops["qft_dg"] == 1

    def test_empty_gate_operator_is_identity(self):
        gate = QuadraticFormGate(num_result_qubits=2)
        matrix = Operator(gate).data
        assert np.allclose(matrix, np.eye(2 ** gate.num_qubits), atol=1e-10)

    def test_definition_registers(self):
        gate = QuadraticFormGate(num_result_qubits=3, linear=[1, 2])
        regs = gate.definition.qregs
        assert [r.size for r in regs] == [2, 3]

    def test_offset_only_creates_phase_gates(self):
        gate = QuadraticFormGate(num_result_qubits=2, offset=1)
        definition = gate.definition
        names = [inst.operation.name for inst in definition.data]
        assert names == ["qft", "p", "p", "qft_dg"]
        phases = [inst.operation.params[0] for inst in definition.data if inst.operation.name == "p"]
        scaling = np.pi * 2 ** (1 - 2)
        assert np.allclose(phases, [scaling, scaling * 2])

    def test_offset_zero_produces_no_phase_gates(self):
        gate = QuadraticFormGate(num_result_qubits=2, offset=0)
        names = [inst.operation.name for inst in gate.definition.data]
        assert "p" not in names

    def test_linear_and_diagonal_use_controlled_phase(self):
        gate = QuadraticFormGate(num_result_qubits=2, linear=[2], quadratic=[[1]])
        cps = [inst for inst in gate.definition.data if inst.operation.name == "cp"]
        scaling = np.pi * 2 ** (1 - 2)
        # linear[0] + quadratic[0][0] = 3
        expected = [scaling * 3, scaling * 2 * 3]
        assert [inst.operation.params[0] for inst in cps] == pytest.approx(expected)

    def test_diagonal_only_matches_linear(self):
        gate_diag = QuadraticFormGate(num_result_qubits=3, quadratic=[[2]])
        gate_linear = QuadraticFormGate(num_result_qubits=3, linear=[2])
        assert np.allclose(Operator(gate_diag).data, Operator(gate_linear).data)

    def test_quadratic_off_diagonal_uses_mcphase_on_both_orders(self):
        gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 1], [3, 0]])
        definition = gate.definition
        mcphases = [inst for inst in definition.data if inst.operation.name == "mcphase"]
        assert len(mcphases) == 2
        scaling = np.pi * 2 ** (1 - 2)
        value = 1 + 3
        assert [inst.operation.params[0] for inst in mcphases] == pytest.approx(
            [scaling * value, scaling * 2 * value]
        )
        for inst in mcphases:
            qubit_indices = [definition.find_bit(q).index for q in inst.qubits]
            assert qubit_indices[:2] == [0, 1]
            assert qubit_indices[2] in (2, 3)

    def test_quadratic_off_diagonal_control_qubits_order(self):
        gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 5], [0, 0]])
        mcphases = [inst for inst in gate.definition.data if inst.operation.name == "mcphase"]
        assert len(mcphases) == 2
        for inst in mcphases:
            indices = [gate.definition.find_bit(q).index for q in inst.qubits]
            assert indices[:2] == [0, 1]

    def test_linear_gate_qubit_targets(self):
        gate = QuadraticFormGate(num_result_qubits=2, linear=[1])
        cps = [inst for inst in gate.definition.data if inst.operation.name == "cp"]
        assert len(cps) == 2
        for inst, result_index in zip(cps, [1, 2]):
            indices = [gate.definition.find_bit(q).index for q in inst.qubits]
            assert indices == [0, result_index]

    def test_zero_linear_coefficient_skipped(self):
        gate = QuadraticFormGate(num_result_qubits=2, linear=[0, 0])
        assert "cp" not in gate.definition.count_ops()
        assert "mcphase" not in gate.definition.count_ops()

    def test_definition_op_counts_for_mixed_form(self):
        gate = QuadraticFormGate(
            num_result_qubits=3,
            quadratic=[[1, 1], [0, 1]],
            linear=[2, 0],
            offset=-1,
        )
        ops = gate.definition.count_ops()
        # p: 3 result qubits for offset; cp: 2 linear terms * 3; mcphase: 1 pair * 3
        assert ops["p"] == 3
        assert ops["cp"] == 6
        assert ops["mcphase"] == 3
        assert ops["qft"] == 1
        assert ops["qft_dg"] == 1

    def test_definition_is_cached_on_gate(self):
        gate = QuadraticFormGate(num_result_qubits=2, linear=[1])
        first = gate.definition
        second = gate.definition
        assert first is second

    @pytest.mark.parametrize("num_result_qubits", [1, 2, 3])
    def test_gate_definition_is_unitary(self, num_result_qubits):
        gate = QuadraticFormGate(
            num_result_qubits=num_result_qubits,
            quadratic=[[1, 1], [0, -1]],
            linear=[2, -1],
            offset=1,
        )
        matrix = Operator(gate).data
        assert np.allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), atol=1e-10)


# ---------------------------------------------------------------------------
# QuadraticFormGate functional behavior
# ---------------------------------------------------------------------------


class TestQuadraticFormGateBehavior:
    @pytest.mark.parametrize(
        ("quadratic", "linear", "offset", "num_result_qubits"),
        [
            ([[1, 1], [0, 1]], [2, 0], -1, 3),
            ([[0, 1], [2, 0]], [0, -1], 0, 3),
            ([[1, 0], [0, 1]], [0, 0], 1, 2),
            (None, [1], -2, 2),
            ([[3]], None, None, 3),
        ],
    )
    def test_basis_state_transformation(self, quadratic, linear, offset, num_result_qubits):
        gate = QuadraticFormGate(
            num_result_qubits=num_result_qubits,
            quadratic=quadratic,
            linear=linear,
            offset=offset,
        )
        matrix = Operator(gate).data
        n_input = gate.num_input_qubits
        modulus = 2 ** num_result_qubits
        for x in range(2 ** n_input):
            x_bits = [(x >> j) & 1 for j in range(n_input)]
            expected_value = (
                evaluate_form(quadratic, linear, offset, x_bits) + modulus
            ) % modulus
            # result register starts at zero, so input basis index == x
            out_index = output_index_for_input(matrix, x)
            expected_index = (expected_value << n_input) | x
            assert out_index == expected_index

            # amplitude at expected output must be unit magnitude
            output = Statevector(matrix[:, x])
            assert output.probabilities_dict()[format(expected_index, f"0{n_input + num_result_qubits}b")] == (
                pytest.approx(1.0, abs=1e-8)
            )

    def test_two_complement_negative_output(self):
        gate = QuadraticFormGate(num_result_qubits=3, offset=-1)
        matrix = Operator(gate).data
        out = output_index_for_input(matrix, 0)
        assert out >> 1 == 0b111  # -1 mod 8 == 7

    def test_two_complement_negative_minus_three(self):
        gate = QuadraticFormGate(num_result_qubits=3, offset=-3)
        out = output_index_for_input(Operator(gate).data, 0)
        assert out >> 1 == 0b101  # -3 mod 8 == 5

    def test_output_wraps_modulo_two_power(self):
        gate = QuadraticFormGate(num_result_qubits=2, offset=5)
        out = output_index_for_input(Operator(gate).data, 0)
        # 5 mod 4 == 1
        assert out >> 1 == 1

    def test_gate_preserves_input_register(self):
        gate = QuadraticFormGate(
            num_result_qubits=3,
            quadratic=[[1, 1], [0, 1]],
            linear=[2, 0],
            offset=-1,
        )
        matrix = Operator(gate).data
        n_input = gate.num_input_qubits
        n_total = gate.num_qubits
        for x in range(2 ** n_input):
            # every populated output state must retain the original input bits
            for row in range(2 ** n_total):
                if np.abs(matrix[row, x]) > 1e-8:
                    assert (row & ((1 << n_input) - 1)) == x

    def test_quadratic_symmetry_means_a_jk_and_a_kj_are_summed(self):
        gate_a = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 1], [2, 0]])
        gate_b = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 3], [0, 0]])
        assert np.allclose(Operator(gate_a).data, Operator(gate_b).data)

    def test_symmetric_quadratic_double_counts_off_diagonal(self):
        gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[0, 1], [1, 0]])
        matrix = Operator(gate).data
        # x = (1, 1) -> value 2
        out = output_index_for_input(matrix, 0b11)
        assert out >> 2 == 2

    def test_linear_and_quadratic_diagonal_combined(self):
        gate_combined = QuadraticFormGate(
            num_result_qubits=3, quadratic=[[2, 0], [0, 0]], linear=[3, 0]
        )
        gate_linear = QuadraticFormGate(num_result_qubits=3, linear=[5, 0])
        assert np.allclose(Operator(gate_combined).data, Operator(gate_linear).data)


# ---------------------------------------------------------------------------
# QuadraticForm (deprecated) construction
# ---------------------------------------------------------------------------


class TestQuadraticFormInit:
    def test_emits_deprecation_warning(self):
        with pytest.warns(DeprecationWarning, match="QuadraticForm.*deprecated"):
            QuadraticForm(num_result_qubits=2)

    def test_deprecation_message_recommends_gate(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            QuadraticForm(num_result_qubits=2)
        messages = [str(w.message) for w in caught if "QuadraticForm" in str(w.message)]
        assert any("QuadraticFormGate" in msg for msg in messages)

    def test_defaults_and_registers(self):
        form = make_form()
        assert form.name == "Q(x)"
        assert len(form.qregs) == 2
        assert [r.size for r in form.qregs] == [1, 1]
        assert form.num_qubits == 2

    def test_num_result_qubits_deduced(self):
        form = make_form(quadratic=[[1, 0], [0, -2]], linear=[1, 0], offset=-4)
        assert [r.size for r in form.qregs] == [2, 4]
        assert form.num_qubits == 6

    def test_num_input_qubits_derived(self):
        form = make_form(linear=[0, 0, 0], num_result_qubits=2)
        assert form.qregs[0].size == 3
        assert form.qregs[1].size == 2

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"quadratic": [[1]], "linear": [1, 2]},
            {"quadratic": [[1]], "linear": []},
        ],
    )
    def test_mismatching_sizes_raise(self, kwargs):
        with pytest.raises(ValueError, match="Mismatching sizes"):
            make_form(**kwargs)

    def test_parameterized_without_result_qubits_raises(self):
        theta = Parameter("theta")
        with pytest.raises(ValueError, match="may not be parameterized"):
            make_form(quadratic=[[theta, 0], [0, 0]])
        with pytest.raises(ValueError, match="may not be parameterized"):
            make_form(linear=[theta])
        with pytest.raises(ValueError, match="may not be parameterized"):
            make_form(offset=theta)

    def test_parameterized_with_explicit_result_qubits(self):
        theta = Parameter("theta")
        form = make_form(num_result_qubits=3, quadratic=[[theta, 1], [0, -2]], linear=[theta, 0], offset=theta)
        assert form.num_qubits == 2 + 3
        assert len(form.parameters) == 1
        assert theta in form.parameters

    def test_parameterized_form_can_be_bound(self):
        theta = Parameter("theta")
        form = make_form(num_result_qubits=3, quadratic=[[theta]], linear=[0], offset=0)
        bound = form.assign_parameters({theta: 2.0})
        assert len(bound.parameters) == 0
        ops = bound.decompose().count_ops()
        assert ops["cp"] == 3

    def test_numpy_array_inputs_accepted(self):
        quadratic = np.array([[1, 0], [0, 2]])
        linear = np.array([1, 1])
        form = make_form(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=1)
        assert form.num_qubits == 5

    def test_circuit_contains_single_named_gate(self):
        form = make_form(num_result_qubits=3, linear=[1])
        assert len(form.data) == 1
        assert form.data[0].operation.name == "Q(x)"
        inner = form.data[0].operation.definition
        assert inner is not None
        assert inner.count_ops()["cp"] == 3

    def test_required_result_qubits_static(self):
        assert QuadraticForm.required_result_qubits([[1, 1], [0, 1]], [2, 0], 1) == 4


# ---------------------------------------------------------------------------
# QuadraticForm functional behavior
# ---------------------------------------------------------------------------


class TestQuadraticFormBehavior:
    @pytest.mark.parametrize(
        ("quadratic", "linear", "offset", "num_result_qubits"),
        [
            ([[1, 1], [0, 1]], [2, 0], -1, 3),
            ([[0, 1], [2, 0]], [0, -1], 0, 3),
            (None, [1], -2, 2),
            ([[3]], None, None, 3),
            (None, None, 5, 3),
        ],
    )
    def test_basis_state_with_zero_result_matches_quadratic_form(
        self, quadratic, linear, offset, num_result_qubits
    ):
        form = make_form(
            num_result_qubits=num_result_qubits,
            quadratic=quadratic,
            linear=linear,
            offset=offset,
        )
        matrix = Operator(form).data
        n_input = len(form.qregs[0])
        modulus = 2 ** num_result_qubits
        for x in range(2 ** n_input):
            x_bits = [(x >> j) & 1 for j in range(n_input)]
            expected_value = (
                evaluate_form(quadratic, linear, offset, x_bits) + modulus
            ) % modulus
            out_index = output_index_for_input(matrix, x)
            assert out_index == (expected_value << n_input) | x

    def test_matches_gate_on_zero_result_subspace(self):
        kwargs = dict(quadratic=[[1, 1], [0, 1]], linear=[2, 0], offset=-1, num_result_qubits=3)
        form = make_form(**kwargs)
        gate = QuadraticFormGate(**kwargs)
        form_matrix = Operator(form).data
        gate_matrix = Operator(gate).data
        for x in range(4):
            form_out = output_index_for_input(form_matrix, x)
            gate_out = output_index_for_input(gate_matrix, x)
            assert form_out == gate_out

    def test_little_endian_true_default(self):
        default = make_form(num_result_qubits=3, quadratic=[[1]], linear=[0], offset=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            explicit = QuadraticForm(
                num_result_qubits=3,
                quadratic=[[1]],
                linear=[0],
                offset=0,
                little_endian=True,
            )
        assert np.allclose(Operator(default).data, Operator(explicit).data)

    @pytest.mark.parametrize("num_result_qubits", [2, 3, 4])
    def test_little_endian_false_reverses_result_bits(self, num_result_qubits):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            form_le = QuadraticForm(
                num_result_qubits=num_result_qubits,
                quadratic=[[1]],
                offset=0,
                little_endian=True,
            )
            form_be = QuadraticForm(
                num_result_qubits=num_result_qubits,
                quadratic=[[1]],
                offset=0,
                little_endian=False,
            )
        le_matrix = Operator(form_le).data
        be_matrix = Operator(form_be).data
        le_out = output_index_for_input(le_matrix, 1) >> 1
        be_out = output_index_for_input(be_matrix, 1) >> 1
        reversed_bits = int(format(le_out, f"0{num_result_qubits}b")[::-1], 2)
        assert be_out == reversed_bits

    def test_form_is_unitary(self):
        form = make_form(
            num_result_qubits=2,
            quadratic=[[1, 1], [0, 1]],
            linear=[2, 0],
            offset=-1,
        )
        matrix = Operator(form).data
        assert np.allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), atol=1e-10)

    def test_form_does_not_depend_on_offset_being_none_vs_zero(self):
        form_none = make_form(num_result_qubits=3, linear=[1], offset=None)
        form_zero = make_form(num_result_qubits=3, linear=[1], offset=0)
        assert np.allclose(Operator(form_none).data, Operator(form_zero).data)

    def test_form_negative_offset_two_complement(self):
        form = make_form(num_result_qubits=3, offset=-1)
        out = output_index_for_input(Operator(form).data, 0)
        assert out >> 1 == 0b111


# ---------------------------------------------------------------------------
# validate_parameter
# ---------------------------------------------------------------------------


class TestValidateParameter:
    @pytest.fixture
    def gate(self):
        return QuadraticFormGate(num_result_qubits=2)

    @pytest.mark.parametrize(
        "value",
        [1, 1.5, np.int64(2), np.float64(2.5), np.int32(3), np.float32(1.25)],
    )
    def test_scalar_numbers_accepted(self, gate, value):
        assert gate.validate_parameter(value) == value

    def test_parameter_expression_accepted(self, gate):
        theta = Parameter("theta")
        assert gate.validate_parameter(theta) is theta

    @pytest.mark.parametrize(
        "value",
        [
            [1, 2.0],
            [[1, 2.0], [3, 4]],
            (1, 2),
            [[1, 2], (3, 4)],
            np.array([[1, 2], [3, 4]]),
            [],
            [[], []],
        ],
    )
    def test_sequences_of_valid_values_accepted(self, gate, value):
        assert gate.validate_parameter(value) is value or gate.validate_parameter(value) == value

    def test_nested_invalid_parameter_raises_circuit_error(self, gate):
        with pytest.raises(CircuitError, match="Invalid parameter type"):
            gate.validate_parameter([[1, object()]])

    def test_ragged_nested_invalid_raises_circuit_error(self, gate):
        with pytest.raises(CircuitError, match="Invalid parameter type"):
            gate.validate_parameter([[1], [2, object()]])

    def test_object_dtype_numpy_array_with_strings_raises(self, gate):
        with pytest.raises(CircuitError, match="Invalid parameter type"):
            gate.validate_parameter(np.array([[1, "bad"]], dtype=object))

    def test_invalid_scalar_raises_circuit_error(self, gate):
        with pytest.raises(CircuitError):
            gate.validate_parameter(object())

    def test_complex_is_invalid(self, gate):
        with pytest.raises(CircuitError):
            gate.validate_parameter(1j)

    def test_string_is_invalid(self, gate):
        with pytest.raises(CircuitError):
            gate.validate_parameter("bad")


# ---------------------------------------------------------------------------
# Additional behavioral invariants
# ---------------------------------------------------------------------------


class TestAdditionalInvariants:
    def test_gate_adds_value_to_arbitrary_result_register_state(self):
        gate = QuadraticFormGate(
            num_result_qubits=2,
            quadratic=[[0, 1], [1, 0]],
            linear=[1, 0],
            offset=0,
        )
        matrix = Operator(gate).data
        n_input = gate.num_input_qubits
        modulus = 2 ** gate.num_result_qubits
        for x in range(2 ** n_input):
            x0 = x & 1
            x1 = (x >> 1) & 1
            value = x0 + 2 * x0 * x1
            for result_state in range(modulus):
                column = (result_state << n_input) | x
                out = int(np.argmax(np.abs(matrix[:, column]))) >> n_input
                assert out == (result_state + value) % modulus

    def test_all_entries_of_gate_operator_have_unit_magnitude(self):
        gate = QuadraticFormGate(
            num_result_qubits=3,
            quadratic=[[1, 1], [0, 1]],
            linear=[2, 0],
            offset=-1,
        )
        matrix = Operator(gate).data
        assert np.allclose(np.abs(matrix[np.abs(matrix) > 1e-8]), 1.0)

    def test_zero_result_qubits_operator_is_identity(self):
        gate = QuadraticFormGate(num_result_qubits=0)
        assert np.allclose(Operator(gate).data, np.eye(2))

    def test_numpy_parameter_array_accepted_by_validate_parameter(self):
        gate = QuadraticFormGate(num_result_qubits=2)
        theta = Parameter("theta")
        value = np.array([[theta, 1], [2, theta]], dtype=object)
        result = gate.validate_parameter(value)
        assert result.shape == (2, 2)

    def test_quadratic_form_is_unitary_on_full_space(self):
        form = make_form(
            num_result_qubits=2,
            quadratic=[[0, 1], [1, 0]],
            linear=[1, 0],
            offset=0,
        )
        matrix = Operator(form).data
        assert np.allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), atol=1e-10)

    def test_quadratic_form_column_probabilities_sum_to_one(self):
        form = make_form(
            num_result_qubits=2,
            quadratic=[[0, 1], [1, 0]],
            linear=[1, 0],
            offset=0,
        )
        matrix = Operator(form).data
        probabilities = np.abs(matrix) ** 2
        assert np.allclose(probabilities.sum(axis=0), 1.0)

    def test_form_does_not_modify_input_coefficients(self):
        quadratic = [[1, 1], [0, 1]]
        linear = [2, 0]
        make_form(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=-1)
        assert quadratic == [[1, 1], [0, 1]]
        assert linear == [2, 0]

    def test_gate_does_not_modify_input_coefficients(self):
        quadratic = [[1, 1], [0, 1]]
        linear = [2, 0]
        QuadraticFormGate(
            num_result_qubits=3, quadratic=quadratic, linear=linear, offset=-1
        )
        assert quadratic == [[1, 1], [0, 1]]
        assert linear == [2, 0]

# === Segment 1 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator

def _qform_value(quadratic, linear, offset, x):
    """Evaluate f(x) = x^T Q x + l^T x + offset."""
    x = np.asarray(x, dtype=float)
    val = float(offset)
    if linear is not None and len(linear) > 0:
        val += float(np.dot(np.asarray(linear, dtype=float), x))
    if quadratic is not None and len(quadratic) > 0:
        Q = np.asarray(quadratic, dtype=float)
        val += float(x @ Q @ x)
    return val

def _qft_matrix(m):
    """Little-endian QFT matrix of size 2**m (no swaps)."""
    n = 2 ** m
    qft = np.zeros((n, n), dtype=complex)
    for a in range(n):
        for b in range(n):
            qft[a, b] = np.exp(2j * np.pi * a * b / n) / np.sqrt(n)
    return qft

def _expected_result_state(f, m):
    """Expected result-register state for value f with m result qubits."""
    n = 2 ** m
    phases = np.exp(1j * 2 * np.pi * f / n * np.arange(n))
    qft = _qft_matrix(m)
    iqft = qft.conj().T
    return iqft @ (phases / np.sqrt(n))

def _assert_gate_semantics(gate, quadratic, linear, offset, num_input, num_result):
    """Assert exact action of a QuadraticFormGate on all computational inputs."""
    op = Operator(gate)
    dim = 2 ** (num_input + num_result)
    assert op.data.shape == (dim, dim)
    for k in range(2 ** num_input):
        x_bits = [k >> i & 1 for i in range(num_input)]
        f = _qform_value(quadratic, linear, offset, x_bits)
        if abs(f - round(f)) < 1e-09:
            r = int(round(f)) % 2 ** num_result
            expected = np.zeros(dim, dtype=complex)
            expected[k + r * 2 ** num_input] = 1.0
        else:
            expected = np.zeros(dim, dtype=complex)
            expected[k * 2 ** num_result:(k + 1) * 2 ** num_result] = _expected_result_state(f, num_result)
        np.testing.assert_allclose(op.data[:, k], expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_required_result_qubits_positive_and_negative_s1_1():
    Q = [[1.0, 2.0], [0.0, 3.0]]
    l = [0.0, 0.0]
    off = 0.0
    assert QuadraticFormGate.required_result_qubits(Q, l, off) == 4
    Qn = [[-1.0, -2.0], [0.0, -3.0]]
    assert QuadraticFormGate.required_result_qubits(Qn, l, off) == 4
    Qm = [[-1.0, 2.0], [0.0, -2.0]]
    assert QuadraticFormGate.required_result_qubits(Qm, l, off) == 3
    assert QuadraticFormGate.required_result_qubits([], [], 5.0) == 4
    assert QuadraticFormGate.required_result_qubits([], [], 0.0) == 1

def test_qsc_r1_required_result_qubits_fractional_s1_2():
    assert QuadraticFormGate.required_result_qubits([], [0.5], 0.0) == 2
    assert QuadraticFormGate.required_result_qubits([], [-0.5], 0.0) == 1

def test_qsc_r1_gate_construction_and_attributes_s1_3():
    Q = [[1.0, 2.0], [3.0, 4.0]]
    l = [0.5, -0.5]
    off = 1.25
    gate = QuadraticFormGate(quadratic=Q, linear=l, offset=off)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == QuadraticFormGate.required_result_qubits(Q, l, off)
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits
    assert gate.label == 'Q(x)'
    assert gate.quadratic == Q
    assert gate.linear == l
    assert gate.offset == off

def test_qsc_r1_gate_mismatched_sizes_raises_s1_4():
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0])

def test_qsc_r1_gate_defaults_s1_5():
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_qubits == 2

def test_qsc_r1_gate_validate_parameter_valid_types_s1_6():
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(3.5) == 3.5
    assert gate.validate_parameter(np.int64(2)) == 2
    assert gate.validate_parameter(np.float64(1.5)) == 1.5
    seq = [1, 2.0, np.int32(3)]
    assert gate.validate_parameter(seq) is seq
    mat = [[1, 2.0], [3, 4.0]]
    assert gate.validate_parameter(mat) is mat
    arr = np.array([1.0, 2.0])
    assert gate.validate_parameter(arr) is arr

def test_qsc_r1_gate_validate_parameter_invalid_raises_s1_7():
    gate = QuadraticFormGate(quadratic=[[1.0]], linear=[1.0], offset=0.0)
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([['a', 'b'], ['c', 'd']])
    with pytest.raises(CircuitError):
        gate.validate_parameter(['a', 'b'])

def test_qsc_r1_gate_define_linear_only_exact_phase_s1_8():
    gate = QuadraticFormGate(num_result_qubits=2, linear=[1.0], offset=0.0)
    _assert_gate_semantics(gate, None, [1.0], 0.0, 1, 2)

def test_qsc_r1_gate_define_offset_only_exact_phase_s1_9():
    gate = QuadraticFormGate(num_result_qubits=2, offset=1.0)
    _assert_gate_semantics(gate, None, None, 1.0, 1, 2)

def test_qsc_r1_gate_define_quadratic_exact_s1_10():
    Q = [[0.0, 1.0], [1.0, 0.0]]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=Q)
    _assert_gate_semantics(gate, Q, None, 0.0, 2, 2)

def test_qsc_r1_gate_define_diagonal_quadratic_s1_11():
    Q = [[1.0, 0.0], [0.0, 2.0]]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=Q)
    _assert_gate_semantics(gate, Q, None, 0.0, 2, 2)

def test_qsc_r1_gate_define_negative_values_s1_12():
    gate = QuadraticFormGate(num_result_qubits=2, linear=[-1.0], offset=0.0)
    _assert_gate_semantics(gate, None, [-1.0], 0.0, 1, 2)

def test_qsc_r1_gate_define_combined_offset_linear_quadratic_s1_13():
    Q = [[0.0, 1.0], [0.0, 0.0]]
    l = [1.0, 2.0]
    off = 1.0
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=off)
    _assert_gate_semantics(gate, Q, l, off, 2, 3)

def test_qsc_r1_gate_define_symmetric_quadratic_offdiag_s1_14():
    Q = [[0.0, 1.0], [1.0, 0.0]]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=Q)
    _assert_gate_semantics(gate, Q, None, 0.0, 2, 2)

def test_qsc_r1_gate_define_asymmetric_quadratic_s1_15():
    Q = [[0.0, 1.0], [0.0, 0.0]]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=Q)
    _assert_gate_semantics(gate, Q, None, 0.0, 2, 2)

def test_qsc_r1_gate_define_negative_offset_s1_16():
    gate = QuadraticFormGate(num_result_qubits=2, offset=-1.0)
    _assert_gate_semantics(gate, None, None, -1.0, 1, 2)

def test_qsc_r1_gate_define_one_result_qubit_s1_17():
    gate = QuadraticFormGate(num_result_qubits=1, linear=[1.0])
    _assert_gate_semantics(gate, None, [1.0], 0.0, 1, 1)

def test_qsc_r1_gate_define_four_result_qubits_s1_18():
    gate = QuadraticFormGate(num_result_qubits=4, linear=[1.0])
    _assert_gate_semantics(gate, None, [1.0], 0.0, 1, 4)

def test_qsc_r1_gate_define_zero_entries_skipped_s1_19():
    Q = [[0.0, 0.0], [0.0, 0.0]]
    l = [0.0, 0.0]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=Q, linear=l, offset=0.0)
    _assert_gate_semantics(gate, Q, l, 0.0, 2, 2)

def test_qsc_r1_gate_define_diagonal_only_quadratic_s1_20():
    Q = [[1.0, 0.0], [0.0, 2.0]]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=Q)
    _assert_gate_semantics(gate, Q, None, 0.0, 2, 2)

def test_qsc_r1_gate_define_offdiag_only_quadratic_s1_21():
    Q = [[0.0, 1.0], [1.0, 0.0]]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=Q)
    _assert_gate_semantics(gate, Q, None, 0.0, 2, 2)

def test_qsc_r1_gate_define_mixed_diag_offdiag_s1_22():
    Q = [[1.0, 1.0], [1.0, 2.0]]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q)
    _assert_gate_semantics(gate, Q, None, 0.0, 2, 3)

def test_qsc_r1_gate_define_three_input_qubits_s1_23():
    l = [1.0, 2.0, 4.0]
    gate = QuadraticFormGate(num_result_qubits=3, linear=l)
    _assert_gate_semantics(gate, None, l, 0.0, 3, 3)

def test_qsc_r1_gate_define_3x3_quadratic_and_linear_s1_24():
    Q = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    l = [1.0, 1.0, 1.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l)
    _assert_gate_semantics(gate, Q, l, 0.0, 3, 3)

def test_qsc_r1_gate_define_3x3_quadratic_offdiag_s1_25():
    Q = [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q)
    _assert_gate_semantics(gate, Q, None, 0.0, 3, 3)

def test_qsc_r1_gate_define_3x3_quadratic_asymmetric_s1_26():
    Q = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q)
    _assert_gate_semantics(gate, Q, None, 0.0, 3, 3)

def test_qsc_r1_gate_define_3x3_quadratic_offset_s1_27():
    Q = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, offset=1.0)
    _assert_gate_semantics(gate, Q, None, 1.0, 3, 3)

def test_qsc_r1_gate_define_3x3_quadratic_linear_offset_s1_28():
    Q = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    l = [1.0, 1.0, 1.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=1.0)
    _assert_gate_semantics(gate, Q, l, 1.0, 3, 3)

def test_qsc_r1_gate_define_3x3_negative_s1_29():
    Q = [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
    l = [-1.0, -1.0, -1.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=-1.0)
    _assert_gate_semantics(gate, Q, l, -1.0, 3, 3)

def test_qsc_r1_gate_define_3x3_mixed_signs_s1_30():
    Q = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
    l = [1.0, -1.0, 1.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=1.0)
    _assert_gate_semantics(gate, Q, l, 1.0, 3, 3)

def test_qsc_r1_gate_define_3x3_all_zeros_s1_31():
    Q = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    l = [0.0, 0.0, 0.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=0.0)
    _assert_gate_semantics(gate, Q, l, 0.0, 3, 3)

def test_qsc_r1_gate_define_3x3_all_ones_s1_32():
    Q = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    l = [1.0, 1.0, 1.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=1.0)
    _assert_gate_semantics(gate, Q, l, 1.0, 3, 3)

def test_qsc_r1_gate_define_3x3_all_negative_ones_s1_33():
    Q = [[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]]
    l = [-1.0, -1.0, -1.0]
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=Q, linear=l, offset=-1.0)
    _assert_gate_semantics(gate, Q, l, -1.0, 3, 3)

def test_qsc_r1_gate_is_unitary_s1_34():
    Q = [[1.0, 2.0], [3.0, 4.0]]
    l = [0.5, -0.5]
    off = 1.25
    gate = QuadraticFormGate(quadratic=Q, linear=l, offset=off)
    op = Operator(gate)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_inverse_roundtrip_s1_35():
    Q = [[1.0, 2.0], [0.0, 3.0]]
    l = [0.5, -0.5]
    off = 1.0
    gate = QuadraticFormGate(quadratic=Q, linear=l, offset=off)
    op = Operator(gate)
    inv = Operator(gate.inverse())
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ inv.data, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_deprecation_warning_s1_36():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        qf = QuadraticForm(linear=[1.0], offset=0.0)
        assert any((issubclass(x.category, DeprecationWarning) for x in w))
    assert qf.name == 'Q(x)'

def test_qsc_r1_quadratic_form_mismatched_sizes_raises_s1_37():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1.0, 2.0], [3.0, 4.0]], linear=[1.0])

def test_qsc_r1_quadratic_form_parameterized_without_num_result_raises_s1_38():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        theta = Parameter('theta')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(linear=[theta])
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(offset=theta)
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[theta]])

def test_qsc_r1_quadratic_form_parameterized_with_num_result_ok_s1_39():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        theta = Parameter('theta')
        qf = QuadraticForm(num_result_qubits=2, linear=[theta])
        assert qf.num_parameters == 1

def test_qsc_r1_quadratic_form_required_result_qubits_delegates_s1_40():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        Q = [[1.0, 2.0], [0.0, 3.0]]
        l = [0.0, 0.0]
        n1 = QuadraticForm.required_result_qubits(Q, l, 0.0)
        n2 = QuadraticFormGate.required_result_qubits(Q, l, 0.0)
        assert n1 == n2

def test_qsc_r1_quadratic_form_exact_linear_s1_41():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qf = QuadraticForm(num_result_qubits=2, linear=[1.0], offset=0.0)
    op = Operator(qf)
    col0 = op.data[:, 0]
    expected0 = np.zeros(8, dtype=complex)
    expected0[0] = 1.0
    np.testing.assert_allclose(col0, expected0, rtol=1e-06, atol=1e-07)
    col1 = op.data[:, 1]
    expected1 = np.zeros(8, dtype=complex)
    expected1[3] = 1.0
    np.testing.assert_allclose(col1, expected1, rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_numpy_array_inputs_s1_42():
    Q = np.array([[1.0, 2.0], [0.0, 3.0]])
    l = np.array([0.5, -0.5])
    off = 1.0
    gate = QuadraticFormGate(quadratic=Q, linear=l, offset=off)
    assert gate.num_input_qubits == 2
    op = Operator(gate)
    d = op.data.shape[0]
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r1_gate_empty_quadratic_linear_defaults_s1_43():
    gate = QuadraticFormGate(num_result_qubits=1)
    _assert_gate_semantics(gate, None, None, 0.0, 1, 1)

def test_qsc_r1_gate_quadratic_only_no_linear_s1_44():
    Q = [[1.0, 0.0], [0.0, 1.0]]
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=Q)
    assert gate.linear == []
    _assert_gate_semantics(gate, Q, None, 0.0, 2, 2)

def test_qsc_r1_gate_linear_only_no_quadratic_s1_45():
    l = [1.0, 2.0]
    gate = QuadraticFormGate(num_result_qubits=2, linear=l)
    assert gate.quadratic == []
    _assert_gate_semantics(gate, None, l, 0.0, 2, 2)

# === Segment 2 ===
import math
import warnings
import numpy as np
import pytest
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector

def _make_qf(*args, **kwargs):
    """Instantiate the deprecated QuadraticForm while silencing the warning."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(*args, **kwargs)

def _qf_operator(qf: QuadraticForm) -> np.ndarray:
    return Operator(qf).data

def _expected_phase(quadratic, linear, offset, x_bits, num_result_qubits):
    """First-principles reference phase for a given input bitstring x."""
    n = len(x_bits)
    val = float(offset)
    for j in range(n):
        val += float(linear[j]) * x_bits[j]
    for j in range(n):
        for k in range(n):
            val += float(quadratic[j][k]) * x_bits[j] * x_bits[k]
    return 2.0 * np.pi * val / 2 ** num_result_qubits

def test_qsc_r2_parameterized_quadratic_requires_result_qubits_s2_1():
    """Line 116-124: parameterized quadratic matrix with num_result_qubits=None."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.0], [0.0, 0.0]]
    linear = [0.0, 0.0]
    with pytest.raises(ValueError) as excinfo:
        _make_qf(quadratic=quadratic, linear=linear)
    msg = str(excinfo.value)
    assert 'number of result qubits' in msg
    assert 'parameterized' in msg

def test_qsc_r2_parameterized_linear_requires_result_qubits_s2_2():
    """Line 118: parameterized linear vector with num_result_qubits=None."""
    theta = Parameter('theta')
    quadratic = [[0.0, 0.0], [0.0, 0.0]]
    linear = [theta, 0.0]
    with pytest.raises(ValueError) as excinfo:
        _make_qf(quadratic=quadratic, linear=linear)
    assert 'parameterized' in str(excinfo.value)

def test_qsc_r2_parameterized_offset_requires_result_qubits_s2_3():
    """Line 119: parameterized offset with num_result_qubits=None."""
    theta = Parameter('theta')
    quadratic = [[0.0, 0.0], [0.0, 0.0]]
    linear = [0.0, 0.0]
    with pytest.raises(ValueError) as excinfo:
        _make_qf(quadratic=quadratic, linear=linear, offset=theta)
    assert 'parameterized' in str(excinfo.value)

def test_qsc_r2_parameterized_with_explicit_result_qubits_is_allowed_s2_4():
    """Providing num_result_qubits explicitly bypasses the parameterized check."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.0], [0.0, 0.0]]
    linear = [0.0, 0.0]
    qf = _make_qf(num_result_qubits=3, quadratic=quadratic, linear=linear)
    assert qf.num_qubits == 5
    assert theta in qf.parameters

def test_qsc_r2_parameterized_offset_with_explicit_result_qubits_s2_5():
    theta = Parameter('theta')
    qf = _make_qf(num_result_qubits=2, offset=theta)
    assert qf.num_qubits == 3
    assert theta in qf.parameters

def test_qsc_r2_quadratic_form_unitary_and_involution_s2_6():
    """[O3] The quadratic form circuit is unitary; U @ U† == I."""
    quadratic = [[0.0, 1.0], [1.0, 0.0]]
    linear = [0.5, 0.5]
    offset = 0.0
    qf = _make_qf(quadratic=quadratic, linear=linear, offset=offset)
    U = _qf_operator(qf)
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadratic_form_mismatched_sizes_raises_s2_7():
    """Documented exception contract: mismatching quadratic/linear sizes."""
    with pytest.raises(ValueError) as excinfo:
        _make_qf(quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0])
    assert 'Mismatching sizes' in str(excinfo.value)

def test_qsc_r2_quadratic_form_required_result_qubits_positive_and_negative_s2_8():
    """required_result_qubits handles both positive and negative bounds."""
    n_pos = QuadraticForm.required_result_qubits([[1.0, 1.0], [1.0, 1.0]], [1.0, 1.0], 1.0)
    n_neg = QuadraticForm.required_result_qubits([[-1.0, -1.0], [-1.0, -1.0]], [-1.0, -1.0], -1.0)
    n_mix = QuadraticForm.required_result_qubits([[1.0, -1.0], [-1.0, 1.0]], [1.0, -1.0], 0.0)
    assert n_pos >= 1
    assert n_neg >= 1
    assert n_mix >= 1
    assert n_pos >= n_neg

def test_qsc_r2_quadratic_form_gate_validate_parameter_contracts_s2_9():
    """validate_parameter accepts scalars, 1D and 2D sequences; rejects nested junk."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0])
    assert gate.validate_parameter(3) == 3
    assert gate.validate_parameter(2.5) == 2.5
    vec = [1.0, 2.0]
    assert gate.validate_parameter(vec) == vec
    mat = [[1.0, 2.0], [3.0, 4.0]]
    assert gate.validate_parameter(mat) == mat
    with pytest.raises(CircuitError) as excinfo:
        gate.validate_parameter([['a', 'b'], ['c', 'd']])
    assert 'Invalid parameter type' in str(excinfo.value)

def test_qsc_r2_quadratic_form_gate_required_result_qubits_matches_circuit_s2_10():
    """QuadraticForm.required_result_qubits delegates to QuadraticFormGate."""
    quadratic = [[1.0, 0.5], [0.5, 2.0]]
    linear = [0.25, -0.75]
    offset = 0.5
    n1 = QuadraticForm.required_result_qubits(quadratic, linear, offset)
    n2 = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n1 == n2

def test_qsc_r2_quadratic_form_empty_inputs_defaults_s2_11():
    """Empty quadratic/linear/offset defaults produce a valid 1-input-qubit circuit."""
    qf = _make_qf()
    assert qf.num_qubits >= 2
    U = _qf_operator(qf)
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadratic_form_parameterized_quadratic_with_explicit_result_qubits_s2_12():
    """Parameterized quadratic matrix with explicit num_result_qubits builds a valid circuit."""
    theta = Parameter('theta')
    quadratic = [[theta, 0.0], [0.0, 0.0]]
    linear = [0.0, 0.0]
    qf = _make_qf(num_result_qubits=3, quadratic=quadratic, linear=linear)
    assert qf.num_qubits == 5
    assert theta in qf.parameters
    bound = qf.assign_parameters({theta: 1.0})
    U = Operator(bound).data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)
