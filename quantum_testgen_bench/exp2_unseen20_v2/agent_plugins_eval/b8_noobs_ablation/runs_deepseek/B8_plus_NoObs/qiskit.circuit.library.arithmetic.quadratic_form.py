from __future__ import annotations

# === Segment 0 ===
"""Generated pytest suite for ``qiskit.circuit.library.arithmetic.quadratic_form``.

All symbols are imported from the real installed package.  The read-only
reference copy (``target_source_readonly``) is never imported.
"""


import inspect
import math
import warnings
from collections import Counter
from itertools import product

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.gate import Gate
from qiskit.circuit.library.arithmetic.quadratic_form import (
    QuadraticForm,
    QuadraticFormGate,
)
from qiskit.quantum_info import Operator, Statevector


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_form(**kwargs):
    """Build the deprecated ``QuadraticForm`` while silencing all warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return QuadraticForm(**kwargs)


def num_input_qubits(quadratic, linear):
    return max(1, len(linear) if linear else 0, len(quadratic) if quadratic else 0)


def classical_value(x, quadratic, linear, offset):
    """x^T A x + x^T b + c for a 0/1 vector ``x``."""
    n = len(x)
    val = offset
    if quadratic is not None:
        for i in range(n):
            for j in range(n):
                val += x[i] * quadratic[i][j] * x[j]
    if linear is not None:
        for i in range(len(linear)):
            val += x[i] * linear[i]
    return int(val)


def _as_instruction(obj):
    return obj.to_instruction() if isinstance(obj, QuantumCircuit) else obj


def basis_index(gadget, x, n, m):
    """Apply ``gadget`` to |x>|0>; return (index, amplitude) of the output state.

    Also asserts the output really is a computational basis state (up to a
    global phase), which is the documented behaviour on this input subspace.
    """
    qc = QuantumCircuit(n + m)
    for i, bit in enumerate(x):
        if bit:
            qc.x(i)
    qc.append(_as_instruction(gadget), range(n + m))
    data = Statevector(qc).data
    idx = int(np.argmax(np.abs(data)))
    amp = data[idx]
    residual = data.copy()
    residual[idx] -= amp
    assert np.linalg.norm(residual) < 1e-9
    assert abs(abs(amp) - 1.0) < 1e-9
    return idx, amp


def result_little_endian(idx, n, m):
    """Read the result register (qubits n..n+m-1) as a little-endian integer."""
    return sum(((idx >> (n + i)) & 1) << i for i in range(m))


def result_big_endian(idx, n, m):
    return sum(((idx >> (n + i)) & 1) << (m - 1 - i) for i in range(m))


# (quadratic, linear, offset) tuples exercised throughout the suite.
FORMS = [
    ([[1]], [0], 0),
    ([[1, 2], [3, 4]], [5, 6], 7),
    ([[0, 1], [0, 0]], [0, 0], 0),
    (None, [1, -2, 3], 0),
    ([[1, 0, 0], [0, -1, 0], [0, 0, 2]], None, -5),
    (None, None, 10),
    (None, [-3], 0),
]


def _form_id(form):
    quadratic, linear, offset = form
    return f"A={quadratic},b={linear},c={offset}"


FORM_IDS = [_form_id(f) for f in FORMS]


# --------------------------------------------------------------------------- #
# required_result_qubits
# --------------------------------------------------------------------------- #
class TestRequiredResultQubits:
    @pytest.mark.parametrize(
        "quadratic,linear,offset,expected",
        [
            ([], [], 0, 1),
            ([], [], 1, 2),
            ([], [], 2, 3),
            ([], [], -1, 1),
            ([], [], -2, 2),
            ([[1]], [], 0, 2),
            ([[4]], [], 0, 4),
            ([], [1], 0, 2),
            ([], [-1], 0, 1),
            ([], [-2], 0, 2),
            ([[0, 1], [0, 0]], [], 0, 2),
            ([[-1, 0], [0, 0]], [], 0, 1),
            ([[1, 1], [1, 1]], [], 0, 4),
            ([], [], 3, 3),
            ([], [], 4, 4),
            ([], [2, -2], 0, 3),
            ([[2]], [], -1, 3),
        ],
    )
    def test_known_values(self, quadratic, linear, offset, expected):
        assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected
        assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == expected

    def test_returns_plain_int(self):
        out = QuadraticFormGate.required_result_qubits([[1, 2], [3, 4]], [5, 6], 7)
        assert isinstance(out, int)
        assert not isinstance(out, bool)

    def test_numpy_inputs_match_list_inputs(self):
        a_list = QuadraticFormGate.required_result_qubits([[1, 2], [3, 4]], [1, 2], -3)
        a_numpy = QuadraticFormGate.required_result_qubits(
            np.array([[1, 2], [3, 4]]), np.array([1, 2]), -3
        )
        assert a_list == a_numpy

    def test_class_method_is_static(self):
        # Must be a real staticmethod, callable straight from the class.
        assert isinstance(
            inspect.getattr_static(QuadraticForm, "required_result_qubits"), staticmethod
        )
        assert isinstance(
            inspect.getattr_static(QuadraticFormGate, "required_result_qubits"), staticmethod
        )
        # No instance required.
        assert QuadraticForm.required_result_qubits([], [], 0) == 1

    @pytest.mark.parametrize("seed", range(5))
    def test_bounds_cover_all_achievable_values(self, seed):
        """Every value Q(x) for x in {0,1}^n must fit in the deduced width."""
        rng = np.random.default_rng(seed)
        n = 3
        quadratic = rng.integers(-3, 4, size=(n, n)).tolist()
        linear = rng.integers(-3, 4, size=n).tolist()
        offset = int(rng.integers(-5, 6))
        m = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
        assert m >= 1
        lo, hi = -(1 << (m - 1)), (1 << (m - 1)) - 1
        for x in product([0, 1], repeat=n):
            value = classical_value(x, quadratic, linear, offset)
            assert lo <= value <= hi, (m, x, value)

    def test_bounds_equation_explicit(self):
        # 1 + max(ceil(log2(max(-min,1))), ceil(log2(max+1)))
        cases = [
            ([[0, 1], [0, 0]], [], 0),   # min 0, max 1
            ([[1, 1], [1, 1]], [], 0),   # min 0, max 4
            ([], [-3, 2], 5),            # min -3, max 7
        ]
        for quadratic, linear, offset in cases:
            q = [] if quadratic is None else quadratic
            lin = [] if linear is None else linear
            expected_min = (
                sum(min(0, v) for row in q for v in row)
                + sum(min(0, v) for v in lin)
                + min(0, offset)
            )
            expected_max = (
                sum(max(0, v) for row in q for v in row)
                + sum(max(0, v) for v in lin)
                + max(0, offset)
            )
            expected = 1 + max(
                math.ceil(math.log2(max(-expected_min, 1))),
                math.ceil(math.log2(expected_max + 1)),
            )
            assert (
                QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
                == expected
            )


# --------------------------------------------------------------------------- #
# QuadraticFormGate construction
# --------------------------------------------------------------------------- #
class TestQuadraticFormGateConstruction:
    def test_defaults(self):
        gate = QuadraticFormGate()
        assert gate.quadratic == []
        assert gate.linear == []
        assert gate.offset == 0
        assert gate.num_input_qubits == 1
        assert gate.num_result_qubits == 1
        assert gate.num_qubits == 2
        assert gate.name == "QuadraticForm"
        assert gate.label == "Q(x)"

    @pytest.mark.parametrize(
        "quadratic,linear,expected_input",
        [
            (None, None, 1),
            ([[1]], None, 1),
            (None, [1], 1),
            (None, [1, 2], 2),
            ([[1, 0], [0, 1]], None, 2),
            ([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [0, 0, 0], 3),
        ],
    )
    def test_num_input_qubits(self, quadratic, linear, expected_input):
        m = QuadraticFormGate.required_result_qubits(quadratic or [], linear or [], 0)
        gate = QuadraticFormGate(num_result_qubits=m, quadratic=quadratic, linear=linear)
        assert gate.num_input_qubits == expected_input
        assert gate.num_qubits == expected_input + m

    def test_deduced_num_result_qubits(self):
        quadratic, linear, offset = [[1, 2], [3, 4]], [5, 6], 7
        gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
        assert gate.num_result_qubits == QuadraticFormGate.required_result_qubits(
            quadratic, linear, offset
        )
        assert gate.num_qubits == 2 + gate.num_result_qubits

    def test_explicit_num_result_qubits_is_respected(self):
        gate = QuadraticFormGate(num_result_qubits=4, quadratic=[[1]])
        assert gate.num_result_qubits == 4
        assert gate.num_qubits == 1 + 4

    def test_zero_result_qubits(self):
        gate = QuadraticFormGate(num_result_qubits=0, linear=[3])
        assert gate.num_result_qubits == 0
        assert gate.num_qubits == gate.num_input_qubits == 1

    def test_attributes_are_stored(self):
        quadratic, linear = [[1, 2], [3, 4]], [5, 6]
        gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=7)
        assert gate.quadratic == quadratic
        assert gate.linear == linear
        assert gate.offset == 7

    def test_custom_label(self):
        gate = QuadraticFormGate(quadratic=[[1]], label="my-form")
        assert gate.label == "my-form"
        assert gate.name == "QuadraticForm"

    def test_numpy_inputs_accepted(self):
        gate = QuadraticFormGate(
            quadratic=np.array([[1, 2], [3, 4]]), linear=np.array([5, 6]), offset=7
        )
        assert gate.num_input_qubits == 2
        assert gate.num_qubits == 8

    def test_none_inputs_become_empty(self):
        gate = QuadraticFormGate(quadratic=None, linear=None, offset=None)
        assert gate.quadratic == []
        assert gate.linear == []
        assert gate.offset == 0

    def test_mismatching_sizes_raise(self):
        with pytest.raises(ValueError, match="Mismatching sizes"):
            QuadraticFormGate(quadratic=[[1, 0], [0, 1]], linear=[1, 2, 3])

    def test_single_side_given_does_not_raise(self):
        # Only a mismatch of two explicitly given, differently sized inputs is an error.
        QuadraticFormGate(quadratic=[[1, 0], [0, 1]])
        QuadraticFormGate(linear=[1, 2, 3])

    def test_is_a_gate(self):
        gate = QuadraticFormGate(quadratic=[[1]])
        assert isinstance(gate, Gate)
        assert gate.num_qubits == 3

    def test_inverse_is_gate_of_same_width(self):
        gate = QuadraticFormGate(quadratic=[[1]])
        inverse = gate.inverse()
        assert isinstance(inverse, Gate)
        assert inverse.num_qubits == gate.num_qubits

    def test_matching_sizes_are_accepted(self):
        gate = QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[5, 6])
        assert gate.num_input_qubits == 2

    def test_quadratic_longer_than_linear_raises(self):
        with pytest.raises(ValueError, match="Mismatching sizes"):
            QuadraticFormGate(quadratic=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], linear=[1, 2])

    def test_linear_longer_than_quadratic_raises(self):
        with pytest.raises(ValueError, match="Mismatching sizes"):
            QuadraticFormGate(quadratic=[[1]], linear=[1, 2, 3])

    def test_zero_result_qubits_definition_builds(self):
        gate = QuadraticFormGate(num_result_qubits=0, linear=[3])
        assert gate.num_qubits == 1
        assert gate.definition.num_qubits == 1

    def test_label_default_and_override_preserved(self):
        assert QuadraticFormGate().label == "Q(x)"
        assert QuadraticFormGate(label="custom").label == "custom"


# --------------------------------------------------------------------------- #
# validate_parameter
# --------------------------------------------------------------------------- #
class TestValidateParameter:
    @pytest.mark.parametrize(
        "value", [5, 1.5, np.int64(3), np.float64(2.5), Parameter("x")]
    )
    def test_valid_scalars_returned_unchanged(self, value):
        gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]])
        assert gate.validate_parameter(value) is value

    @pytest.mark.parametrize(
        "value",
        [[1, 2, 3], [[1, 2], [3, 4]], np.array([1.0, 2.0]), np.array([[1, 2], [3, 4]])],
    )
    def test_valid_sequences_returned_unchanged(self, value):
        gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]])
        assert gate.validate_parameter(value) is value

    def test_invalid_nested_sequence_raises_circuit_error(self):
        gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]])
        with pytest.raises(CircuitError, match="Invalid parameter type"):
            gate.validate_parameter([[1, "a"]])

    def test_string_raises_circuit_error(self):
        gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]])
        with pytest.raises(CircuitError, match="Invalid parameter type"):
            gate.validate_parameter("abc")

    @pytest.mark.parametrize("value", [[1, "a"], [1, [2]]])
    def test_mixed_scalar_sequence_raises_type_error(self, value):
        # The sequence branch falls through to iterating a scalar element.
        gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]])
        with pytest.raises(TypeError):
            gate.validate_parameter(value)

    def test_nested_sequence_of_valid_values_is_ok(self):
        gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1]])
        value = [[1, 0], [0, 1]]
        assert gate.validate_parameter(value) is value


# --------------------------------------------------------------------------- #
# QuadraticFormGate definition structure
# --------------------------------------------------------------------------- #
class TestQuadraticFormGateDefinition:
    def test_definition_width_and_terminal_gates(self):
        gate = QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
        definition = gate.definition
        assert definition.num_qubits == gate.num_qubits == 8
        names = [inst.operation.name for inst in definition.data]
        assert names[0] == "qft"
        assert names[-1] == "qft_dg"

    def test_gate_counts_full_case(self):
        gate = QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
        counts = Counter(inst.operation.name for inst in gate.definition.data)
        m = gate.num_result_qubits  # 6
        assert counts["p"] == m  # offset contributes one phase per result qubit
        assert counts["cp"] == 2 * m  # two inputs, each with a nonzero linear value
        assert counts["mcphase"] == m  # single nonzero off-diagonal pair
        assert counts["qft"] == 1
        assert counts["qft_dg"] == 1

    def test_no_offset_means_no_phase_gates(self):
        gate = QuadraticFormGate(quadratic=[[1]], linear=[0])
        counts = Counter(inst.operation.name for inst in gate.definition.data)
        assert "p" not in counts
        assert counts["cp"] == gate.num_result_qubits
        assert "mcphase" not in counts

    def test_offset_only(self):
        gate = QuadraticFormGate(offset=5)
        counts = Counter(inst.operation.name for inst in gate.definition.data)
        assert counts["p"] == gate.num_result_qubits
        assert "cp" not in counts
        assert "mcphase" not in counts

    def test_all_zero_coefficients(self):
        gate = QuadraticFormGate(quadratic=[[0]])
        counts = Counter(inst.operation.name for inst in gate.definition.data)
        assert counts.get("p", 0) == 0
        assert counts.get("cp", 0) == 0
        assert counts.get("mcphase", 0) == 0

    def test_definition_contains_parameters(self):
        p = Parameter("p")
        gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[p]])
        assert p in gate.definition.parameters

    def test_offset_phase_angles_scale_by_two(self):
        offset = 5
        gate = QuadraticFormGate(offset=offset)
        m = gate.num_result_qubits
        scaling = np.pi * 2 ** (1 - m)
        angles = [
            float(inst.operation.params[0])
            for inst in gate.definition.data
            if inst.operation.name == "p"
        ]
        assert len(angles) == m
        for i, angle in enumerate(angles):
            assert angle == pytest.approx(scaling * 2**i * offset)


# --------------------------------------------------------------------------- #
# QuadraticForm (deprecated)
# --------------------------------------------------------------------------- #
class TestQuadraticFormClass:
    def test_deprecation_warning(self):
        with pytest.warns(DeprecationWarning, match="QuadraticForm"):
            QuadraticForm(quadratic=[[1]])

    def test_num_qubits_and_name(self):
        form = make_form(quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
        assert form.num_qubits == 8
        assert form.name == "Q(x)"

    def test_defaults(self):
        form = make_form()
        assert form.num_qubits == 2

    def test_mismatching_sizes_raise(self):
        with pytest.warns(DeprecationWarning):
            with pytest.raises(ValueError, match="Mismatching sizes"):
                QuadraticForm(quadratic=[[1, 0]], linear=[1, 2, 3])

    def test_parameterized_without_num_result_raises(self):
        p = Parameter("p")
        with pytest.warns(DeprecationWarning):
            with pytest.raises(ValueError, match="may not be parameterized"):
                QuadraticForm(quadratic=[[p]])

    def test_parameterized_with_num_result_allowed(self):
        p = Parameter("p")
        form = make_form(num_result_qubits=4, quadratic=[[p]], linear=[p], offset=p)
        assert form.num_qubits == 1 + 4
        assert form.num_parameters == 1

    def test_required_result_qubits_delegates(self):
        quadratic, linear, offset = [[1, -1], [2, 0]], [1, -2], 3
        assert QuadraticForm.required_result_qubits(
            quadratic, linear, offset
        ) == QuadraticFormGate.required_result_qubits(quadratic, linear, offset)


# --------------------------------------------------------------------------- #
# behavioural / value invariants
# --------------------------------------------------------------------------- #
class TestBehaviour:
    @pytest.mark.parametrize("quadratic,linear,offset", FORMS, ids=FORM_IDS)
    def test_gate_maps_basis_states(self, quadratic, linear, offset):
        n = num_input_qubits(quadratic, linear)
        m = QuadraticFormGate.required_result_qubits(quadratic or [], linear or [], offset)
        gate = QuadraticFormGate(num_result_qubits=m, quadratic=quadratic, linear=linear, offset=offset)
        for x in product([0, 1], repeat=n):
            idx, _ = basis_index(gate, x, n, m)
            expected = classical_value(x, quadratic, linear, offset) % (2**m)
            assert result_little_endian(idx, n, m) == expected

    @pytest.mark.parametrize("quadratic,linear,offset", FORMS, ids=FORM_IDS)
    def test_little_endian_form_maps_basis_states(self, quadratic, linear, offset):
        n = num_input_qubits(quadratic, linear)
        m = QuadraticFormGate.required_result_qubits(quadratic or [], linear or [], offset)
        form = make_form(
            num_result_qubits=m,
            quadratic=quadratic,
            linear=linear,
            offset=offset,
            little_endian=True,
        )
        for x in product([0, 1], repeat=n):
            idx, _ = basis_index(form, x, n, m)
            expected = classical_value(x, quadratic, linear, offset) % (2**m)
            assert result_little_endian(idx, n, m) == expected

    @pytest.mark.parametrize("quadratic,linear,offset", FORMS, ids=FORM_IDS)
    def test_big_endian_form_maps_basis_states(self, quadratic, linear, offset):
        n = num_input_qubits(quadratic, linear)
        m = QuadraticFormGate.required_result_qubits(quadratic or [], linear or [], offset)
        form = make_form(
            num_result_qubits=m,
            quadratic=quadratic,
            linear=linear,
            offset=offset,
            little_endian=False,
        )
        for x in product([0, 1], repeat=n):
            idx, _ = basis_index(form, x, n, m)
            expected = classical_value(x, quadratic, linear, offset) % (2**m)
            assert result_big_endian(idx, n, m) == expected

    def test_gate_and_little_endian_form_agree(self):
        quadratic, linear, offset = [[1, 2], [3, 4]], [5, 6], 7
        n, m = 2, 6
        gate = QuadraticFormGate(num_result_qubits=m, quadratic=quadratic, linear=linear, offset=offset)
        form = make_form(
            num_result_qubits=m, quadratic=quadratic, linear=linear, offset=offset
        )
        for x in product([0, 1], repeat=n):
            assert basis_index(gate, x, n, m)[0] == basis_index(form, x, n, m)[0]

    def test_narrow_result_register_wraps_modulo(self):
        # Documented: the value wraps as (Q(x) + 2^m) mod 2^m when it does not fit.
        quadratic, linear, offset = [[1, 2], [3, 4]], [5, 6], 7
        n, m = 2, 3
        gate = QuadraticFormGate(num_result_qubits=m, quadratic=quadratic, linear=linear, offset=offset)
        for x in product([0, 1], repeat=n):
            idx, _ = basis_index(gate, x, n, m)
            expected = classical_value(x, quadratic, linear, offset) % (2**m)
            assert result_little_endian(idx, n, m) == expected

    def test_negative_value_uses_twos_complement(self):
        # Q(x) = -3 -> two's complement in 3 bits is 0b101 = 5.
        n = 1
        m = QuadraticFormGate.required_result_qubits([], [-3], 0)
        assert m == 3
        gate = QuadraticFormGate(num_result_qubits=m, linear=[-3])
        idx, _ = basis_index(gate, (1,), n, m)
        assert result_little_endian(idx, n, m) == (-3) % (2**m) == 5

    def test_input_register_is_unchanged(self):
        quadratic, linear, offset = [[1, 2], [3, 4]], [5, 6], 7
        n, m = 2, 6
        gate = QuadraticFormGate(num_result_qubits=m, quadratic=quadratic, linear=linear, offset=offset)
        for x in product([0, 1], repeat=n):
            idx, _ = basis_index(gate, x, n, m)
            input_bits = tuple((idx >> i) & 1 for i in range(n))
            assert input_bits == x

    def test_operator_matches_definition(self):
        gate = QuadraticFormGate(quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
        assert Operator(gate).equiv(Operator(gate.definition))

    def test_endianness_operators_differ(self):
        quadratic, linear, offset = [[1, 2], [3, 4]], [5, 6], 7
        little = make_form(
            num_result_qubits=6, quadratic=quadratic, linear=linear, offset=offset,
            little_endian=True,
        )
        big = make_form(
            num_result_qubits=6, quadratic=quadratic, linear=linear, offset=offset,
            little_endian=False,
        )
        assert not Operator(little).equiv(Operator(big))


# --------------------------------------------------------------------------- #
# randomized (fixed-seed) cross-checks
# --------------------------------------------------------------------------- #
class TestRandomizedBehaviour:
    @pytest.mark.parametrize("seed", range(4))
    def test_gate_matches_classical_value_all_inputs(self, seed):
        rng = np.random.default_rng(seed)
        n = 3
        quadratic = rng.integers(-3, 4, size=(n, n)).tolist()
        linear = rng.integers(-3, 4, size=n).tolist()
        offset = int(rng.integers(-6, 7))
        m = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
        gate = QuadraticFormGate(
            num_result_qubits=m, quadratic=quadratic, linear=linear, offset=offset
        )
        for x in product([0, 1], repeat=n):
            idx, _ = basis_index(gate, x, n, m)
            expected = classical_value(x, quadratic, linear, offset) % (2**m)
            assert result_little_endian(idx, n, m) == expected

    @pytest.mark.parametrize("seed", range(4))
    def test_deduced_and_explicit_width_agree(self, seed):
        rng = np.random.default_rng(seed + 100)
        n = 2
        quadratic = rng.integers(-2, 3, size=(n, n)).tolist()
        linear = rng.integers(-2, 3, size=n).tolist()
        offset = int(rng.integers(-4, 5))
        deduced = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
        explicit = QuadraticFormGate(
            num_result_qubits=deduced.num_result_qubits,
            quadratic=quadratic,
            linear=linear,
            offset=offset,
        )
        assert Operator(deduced).equiv(Operator(explicit))


# --------------------------------------------------------------------------- #
# further value invariants
# --------------------------------------------------------------------------- #
class TestValueInvariants:
    def test_all_zero_form_yields_zero(self):
        n, m = 2, 1
        gate = QuadraticFormGate(
            num_result_qubits=m, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0
        )
        for x in product([0, 1], repeat=n):
            idx, _ = basis_index(gate, x, n, m)
            assert result_little_endian(idx, n, m) == 0

    def test_offset_only_constant_result(self):
        offset = 3
        m = QuadraticFormGate.required_result_qubits([], [], offset)
        assert m == 3
        gate = QuadraticFormGate(num_result_qubits=m, offset=offset)
        for x in product([0, 1], repeat=gate.num_input_qubits):
            idx, _ = basis_index(gate, x, gate.num_input_qubits, m)
            assert result_little_endian(idx, gate.num_input_qubits, m) == offset % (2**m)

    def test_numpy_inputs_behave_like_lists(self):
        quadratic, linear, offset = [[1, 2], [3, 4]], [5, 6], 7
        list_gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
        np_gate = QuadraticFormGate(
            quadratic=np.array(quadratic), linear=np.array(linear), offset=offset
        )
        assert Operator(list_gate).equiv(Operator(np_gate))

    def test_parameterized_offset_definition_has_parameter(self):
        p = Parameter("p")
        gate = QuadraticFormGate(num_result_qubits=3, offset=p)
        assert p in gate.definition.parameters

    def test_form_attributes_are_stored(self):
        quadratic, linear = [[1]], [2]
        form = make_form(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=4)
        assert form.num_qubits == 1 + 3

    def test_diagonal_equals_linear_contribution(self):
        # x_i * x_i == x_i for binary x_i, so a diagonal-only matrix acts like linear.
        diagonal = QuadraticFormGate(quadratic=[[0, 0], [0, 0]], linear=[2, -1])
        only_linear = QuadraticFormGate(quadratic=[[2, 0], [0, -1]])
        assert Operator(diagonal).equiv(Operator(only_linear))

# === Segment 1 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector

def _make_qf_gate(quadratic=None, linear=None, offset=None, num_result_qubits=None):
    """Construct a QuadraticFormGate, suppressing the deprecation warning."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticFormGate(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset)

def _make_qf_circuit(quadratic=None, linear=None, offset=None, num_result_qubits=None, little_endian=True):
    """Construct a QuadraticForm circuit, suppressing the deprecation warning."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return QuadraticForm(num_result_qubits=num_result_qubits, quadratic=quadratic, linear=linear, offset=offset, little_endian=little_endian)

def _expected_quadratic_form_matrix(quadratic, linear, offset, num_input, num_result):
    """First-principles reference unitary for the quadratic form.

    The circuit maps |x>|0> -> |x>|y> where y = (2*pi / 2^num_result) * f(x)
    encoded in the Fourier basis, with f(x) = offset + sum_i linear_i x_i
    + sum_{i,j} quadratic_{ij} x_i x_j.

    We build the exact diagonal phase matrix on the result register and
    conjugate by the QFT / inverse QFT to obtain the full unitary.
    """
    n_in = num_input
    n_res = num_result
    dim_in = 2 ** n_in
    dim_res = 2 ** n_res
    dim = dim_in * dim_res
    N = dim_res
    qft = np.zeros((N, N), dtype=complex)
    for j in range(N):
        for k in range(N):
            qft[k, j] = np.exp(2j * np.pi * j * k / N) / np.sqrt(N)
    iqft = qft.conj().T
    scaling = np.pi * 2 ** (1 - n_res)
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(dim_in):
        bits = [x >> i & 1 for i in range(n_in)]
        f = offset
        if linear is not None:
            for i in range(n_in):
                f += linear[i] * bits[i]
        if quadratic is not None:
            for i in range(n_in):
                for j in range(n_in):
                    f += quadratic[i][j] * bits[i] * bits[j]
        diag = np.ones(N, dtype=complex)
        for r in range(N):
            diag[r] = np.exp(1j * scaling * f * r)
        block = iqft @ np.diag(diag) @ qft
        U[x * N:(x + 1) * N, x * N:(x + 1) * N] = block
    return U

def _assert_unitary_close(U, V, rtol=1e-06, atol=1e-07):
    np.testing.assert_allclose(U, V, rtol=rtol, atol=atol)

def test_qsc_noobs_r1_required_result_qubits_matches_circuit_staticmethod_s1_1():
    """QuadraticForm.required_result_qubits delegates identically to the gate."""
    q = [[1.0, 0.5], [0.5, -2.0]]
    lin = [0.25, -0.75]
    off = 1.5
    assert QuadraticForm.required_result_qubits(q, lin, off) == QuadraticFormGate.required_result_qubits(q, lin, off)

def test_qsc_noobs_r1_circuit_little_endian_equals_big_endian_swapped_s1_2():
    """little_endian=True and False differ by a bit-reversal on the result register."""
    quadratic = [[0.0, 1.0], [1.0, 0.0]]
    linear = [0.5, -0.5]
    offset = 0.25
    n_res = 3
    circ_le = _make_qf_circuit(quadratic=quadratic, linear=linear, offset=offset, num_result_qubits=n_res, little_endian=True)
    circ_be = _make_qf_circuit(quadratic=quadratic, linear=linear, offset=offset, num_result_qubits=n_res, little_endian=False)
    U_le = Operator(circ_le).data
    U_be = Operator(circ_be).data
    np.testing.assert_allclose(U_le @ U_le.conj().T, np.eye(U_le.shape[0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_be @ U_be.conj().T, np.eye(U_be.shape[0]), rtol=1e-06, atol=1e-07)
    assert not np.allclose(U_le, U_be, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_validate_parameter_accepts_valid_types_s1_3():
    """validate_parameter accepts ints, floats, numpy scalars, Parameters, and nested sequences."""
    gate = _make_qf_gate(linear=[1.0], num_result_qubits=2)
    assert gate.validate_parameter(1) == 1
    assert gate.validate_parameter(1.5) == 1.5
    assert gate.validate_parameter(np.int64(2)) == 2
    assert gate.validate_parameter(np.float64(2.5)) == 2.5
    p = Parameter('theta')
    assert gate.validate_parameter(p) is p
    seq = [1, 2.0, p]
    assert gate.validate_parameter(seq) == seq
    nested = [[1, 2.0], [p, 3]]
    assert gate.validate_parameter(nested) == nested

def test_qsc_noobs_r1_validate_parameter_rejects_invalid_nested_s1_4():
    """validate_parameter raises CircuitError for invalid nested parameter types."""
    gate = _make_qf_gate(linear=[1.0], num_result_qubits=2)
    with pytest.raises(CircuitError):
        gate.validate_parameter([['not_a_number', 1.0]])
    with pytest.raises(CircuitError):
        gate.validate_parameter([[object(), 1.0]])

def test_qsc_noobs_r1_gate_mismatched_sizes_raises_s1_5():
    """Mismatched quadratic/linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_qf_gate(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0], num_result_qubits=2)

def test_qsc_noobs_r1_circuit_mismatched_sizes_raises_s1_6():
    """Mismatched quadratic/linear sizes raise ValueError in QuadraticForm."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        _make_qf_circuit(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0], num_result_qubits=2)

def test_qsc_noobs_r1_circuit_parameterized_without_num_result_raises_s1_7():
    """Parameterized inputs without num_result_qubits raise ValueError."""
    p = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(linear=[p], num_result_qubits=None)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(quadratic=[[p, 0.0], [0.0, 0.0]], num_result_qubits=None)
    with pytest.raises(ValueError, match='may not be parameterized'):
        _make_qf_circuit(offset=p, num_result_qubits=None)

def test_qsc_noobs_r1_gate_parameterized_definition_contains_parameters_s1_8():
    """Parameterized QuadraticFormGate builds a definition with the parameter."""
    p = Parameter('theta')
    gate = _make_qf_gate(linear=[p], num_result_qubits=2)
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 2
    assert gate.num_qubits == 3
    params = gate.definition.parameters
    assert p in params

def test_qsc_noobs_r1_gate_attributes_and_label_s1_9():
    """QuadraticFormGate stores attributes and respects custom label."""
    quadratic = [[0.0, 1.0], [1.0, 0.0]]
    linear = [0.5, -0.5]
    offset = 0.25
    gate = _make_qf_gate(quadratic=quadratic, linear=linear, offset=offset, num_result_qubits=3)
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5
    assert gate.label == 'Q(x)'
    assert gate.name == 'QuadraticForm'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        gate2 = QuadraticFormGate(num_result_qubits=3, quadratic=quadratic, linear=linear, offset=offset, label='custom')
    assert gate2.label == 'custom'

def test_qsc_noobs_r1_gate_default_num_result_qubits_s1_10():
    """When num_result_qubits is None, it is computed from required_result_qubits."""
    linear = [1.0, 1.0]
    gate = _make_qf_gate(linear=linear)
    expected = QuadraticFormGate.required_result_qubits([], linear, 0)
    assert gate.num_result_qubits == expected

def test_qsc_noobs_r1_gate_empty_inputs_defaults_s1_11():
    """Empty quadratic/linear/offset defaults produce a valid 1-input gate."""
    gate = _make_qf_gate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    U = Operator(gate).data
    U_ref = _expected_quadratic_form_matrix(None, None, 0, 1, 1)
    _assert_unitary_close(U, U_ref)

def test_qsc_noobs_r1_circuit_register_layout_s1_12():
    """QuadraticForm circuit has input and result registers of correct sizes."""
    quadratic = [[0.0, 1.0], [1.0, 0.0]]
    linear = [0.5, -0.5]
    circ = _make_qf_circuit(quadratic=quadratic, linear=linear, offset=0.25, num_result_qubits=3)
    assert circ.num_qubits == 5
    assert len(circ.qregs) == 2
    assert circ.qregs[0].size == 2
    assert circ.qregs[1].size == 3
    assert circ.name == 'Q(x)'

def test_qsc_noobs_r1_gate_inverse_roundtrip_s1_13():
    """Applying the gate then its inverse returns the identity."""
    quadratic = [[0.0, 1.0], [1.0, 0.0]]
    linear = [0.5, -0.5]
    offset = 0.25
    gate = _make_qf_gate(quadratic=quadratic, linear=linear, offset=offset, num_result_qubits=3)
    U = Operator(gate).data
    U_inv = Operator(gate.inverse()).data
    np.testing.assert_allclose(U @ U_inv, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_inv @ U, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_gate_adjoint_equals_inverse_s1_14():
    """For a unitary gate, adjoint equals inverse."""
    linear = [1.0, 2.0]
    gate = _make_qf_gate(linear=linear, num_result_qubits=3)
    U = Operator(gate).data
    U_dag = Operator(gate.inverse()).data
    np.testing.assert_allclose(U_dag, U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_zero_quadratic_terms_skipped_s1_15():
    """Zero quadratic/linear/offset terms are skipped but unitary is still correct."""
    quadratic = [[0.0, 0.0], [0.0, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    gate = _make_qf_gate(quadratic=quadratic, linear=linear, offset=offset, num_result_qubits=2)
    U = Operator(gate).data
    U_ref = _expected_quadratic_form_matrix(quadratic, linear, offset, 2, 2)
    _assert_unitary_close(U, U_ref)

def test_qsc_noobs_r1_asymmetric_quadratic_matrix_s1_16():
    """Asymmetric quadratic matrix: only symmetric part contributes."""
    q_asym = [[0.0, 1.0], [0.0, 0.0]]
    q_sym = [[0.0, 0.5], [0.5, 0.0]]
    gate_asym = _make_qf_gate(quadratic=q_asym, num_result_qubits=3)
    gate_sym = _make_qf_gate(quadratic=q_sym, num_result_qubits=3)
    U_asym = Operator(gate_asym).data
    U_sym = Operator(gate_sym).data
    _assert_unitary_close(U_asym, U_sym)

def test_qsc_noobs_r1_quadratic_form_deprecation_warning_s1_17():
    """QuadraticForm emits a DeprecationWarning on construction."""
    with pytest.warns(DeprecationWarning):
        QuadraticForm(linear=[1.0], num_result_qubits=2)

def test_qsc_noobs_r1_quadratic_form_gate_no_deprecation_s1_18():
    """QuadraticFormGate does not emit a deprecation warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        QuadraticFormGate(linear=[1.0], num_result_qubits=2)
    dep = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep) == 0

# === Segment 2 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector

def _quadratic_form_value(quadratic, linear, offset, x):
    """Reference evaluation of the quadratic form on a binary vector x."""
    x = np.asarray(x, dtype=float)
    value = float(offset)
    if linear is not None:
        value += float(np.dot(np.asarray(linear, dtype=float), x))
    if quadratic is not None:
        q = np.asarray(quadratic, dtype=float)
        value += float(x @ q @ x)
    return value

def _expected_phase(quadratic, linear, offset, x, num_result_qubits):
    """Expected phase (in radians) applied to the result register for input x."""
    value = _quadratic_form_value(quadratic, linear, offset, x)
    return 2.0 * np.pi * value / 2 ** num_result_qubits

def _input_bits(index, num_input_qubits):
    """Little-endian bit vector for an integer index."""
    return [index >> j & 1 for j in range(num_input_qubits)]

def test_qsc_noobs_r2_quadratic_form_parameterized_without_num_result_qubits_raises_s2_1():
    """Line 116: parameterized quadratic/linear/offset with num_result_qubits=None raises."""
    theta = Parameter('theta')
    with pytest.raises(ValueError, match='may not be parameterized'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            QuadraticForm(quadratic=[[theta, 0], [0, 0]], linear=[0, 0], offset=0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            QuadraticForm(quadratic=[[0, 0], [0, 0]], linear=[theta, 0], offset=0)
    with pytest.raises(ValueError, match='may not be parameterized'):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            QuadraticForm(quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=theta)

def test_qsc_noobs_r2_quadratic_form_parameterized_with_explicit_num_result_qubits_ok_s2_2():
    """Parameterized inputs are accepted when num_result_qubits is explicitly given."""
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm(num_result_qubits=3, quadratic=[[theta, 0], [0, 0]], linear=[0, 0], offset=0)
    assert qf.num_qubits == 2 + 3
    assert theta in qf.parameters

def test_qsc_noobs_r2_quadratic_form_gate_validate_parameter_fallback_to_super_s2_3():
    """Line 321: validate_parameter falls back to Gate.validate_parameter for non-sequence."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 0]], linear=[0, 0])
    with pytest.raises(CircuitError):
        gate.validate_parameter('not_a_number')
    with pytest.raises(CircuitError):
        gate.validate_parameter({'a': 1})
    with pytest.raises(CircuitError):
        gate.validate_parameter(1 + 2j)

def test_qsc_noobs_r2_quadratic_form_gate_validate_parameter_valid_types_s2_4():
    """Valid parameter types are returned unchanged."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 0]], linear=[0, 0])
    assert gate.validate_parameter(1) == 1
    assert gate.validate_parameter(1.5) == 1.5
    assert gate.validate_parameter(np.int64(3)) == 3
    assert gate.validate_parameter(np.float64(2.5)) == 2.5
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta
    seq = [1, 2.0, np.int64(3)]
    assert gate.validate_parameter(seq) is seq
    mat = [[1, 2], [3.0, 4]]
    assert gate.validate_parameter(mat) is mat
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert gate.validate_parameter(arr) is arr

def test_qsc_noobs_r2_quadratic_form_gate_validate_parameter_invalid_nested_s2_5():
    """Nested sequence with non-numeric element raises CircuitError."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1, 0], [0, 0]], linear=[0, 0])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([['not_a_number', 1]])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1, 2], [3, 'bad']])

def test_qsc_noobs_r2_quadratic_form_gate_definition_identity_on_zero_form_s2_6():
    """A zero quadratic form with zero offset yields the identity operator."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    U = Operator(qc).data
    np.testing.assert_allclose(U, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_quadratic_form_gate_definition_is_unitary_s2_7():
    """The QuadraticFormGate definition is unitary."""
    gate = QuadraticFormGate(num_result_qubits=3, quadratic=[[1, 2], [3, 4]], linear=[5, 6], offset=7)
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    U = Operator(qc).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_quadratic_form_gate_mismatched_sizes_raises_s2_8():
    """Mismatched quadratic/linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1, 0], [0, 0]], linear=[1])

def test_qsc_noobs_r2_quadratic_form_required_result_qubits_delegates_s2_9():
    """QuadraticForm.required_result_qubits delegates to QuadraticFormGate."""
    args = ([[1, -2], [-2, 1]], [1, -1], 0)
    assert QuadraticForm.required_result_qubits(*args) == QuadraticFormGate.required_result_qubits(*args)
