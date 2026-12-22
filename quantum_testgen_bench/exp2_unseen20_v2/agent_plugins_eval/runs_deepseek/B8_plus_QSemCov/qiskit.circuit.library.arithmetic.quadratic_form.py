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
from qiskit.circuit.gate import Gate
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector

def _qform_value(x: np.ndarray, quadratic, linear, offset) -> float:
    """Evaluate x^T Q x + l^T x + offset for a binary vector x."""
    q = np.asarray(quadratic, dtype=float) if quadratic is not None and len(quadratic) else np.zeros((len(x), len(x)))
    l = np.asarray(linear, dtype=float) if linear is not None and len(linear) else np.zeros(len(x))
    return float(x @ q @ x + l @ x + offset)

def _expected_phase(x: np.ndarray, quadratic, linear, offset, num_result_qubits: int) -> float:
    """Phase (in radians) that the result register picks up for input |x>."""
    val = _qform_value(x, quadratic, linear, offset)
    return 2.0 * np.pi * val / 2 ** num_result_qubits

def _input_bits(n: int):
    """Yield all binary vectors of length n (little-endian bit ordering)."""
    for idx in range(2 ** n):
        yield np.array([idx >> k & 1 for k in range(n)], dtype=float)

def _qform_gate_matrix(gate: QuadraticFormGate) -> np.ndarray:
    return Operator(gate).data

def _assert_qform_action(gate: QuadraticFormGate, quadratic, linear, offset):
    """Verify the full unitary action of a QuadraticFormGate on every basis state.

    The gate maps |x>_in |0>_res -> |x>_in * (1/sqrt(2^n)) sum_y exp(2 pi i y f(x)/2^n) |y>_res.
    We check the exact complex amplitudes for every input x and every output y.
    """
    n_in = gate.num_input_qubits
    n_res = gate.num_result_qubits
    U = _qform_gate_matrix(gate)
    dim_in = 2 ** n_in
    dim_res = 2 ** n_res
    dim = dim_in * dim_res
    for x_idx in range(dim_in):
        x = np.array([x_idx >> k & 1 for k in range(n_in)], dtype=float)
        f = _qform_value(x, quadratic, linear, offset)
        col = x_idx
        expected = np.zeros(dim, dtype=complex)
        for y_idx in range(dim_res):
            amp = np.exp(2j * np.pi * y_idx * f / dim_res) / np.sqrt(dim_res)
            expected[x_idx + y_idx * dim_in] = amp
        np.testing.assert_allclose(U[:, col], expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qform_gate_definition_matches_operator_s1_1():
    """The gate's definition circuit must implement the same unitary."""
    quadratic = [[0.5, 0.25], [0.25, -0.5]]
    linear = [0.125, 0.375]
    offset = -0.25
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    U_gate = Operator(gate).data
    U_def = Operator(gate.definition).data
    np.testing.assert_allclose(U_gate, U_def, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qform_gate_is_unitary_s1_2():
    """QuadraticFormGate must be unitary for generic complex-phase parameters."""
    quadratic = [[0.37, 0.73], [0.73, -0.37]]
    linear = [0.37, 0.73]
    offset = 0.73
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    U = Operator(gate).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_required_result_qubits_positive_s1_3():
    """Positive-only coefficients: max bound determines result qubits."""
    quadratic = [[1.0, 0.0], [0.0, 1.0]]
    linear = [1.0, 1.0]
    offset = 1.0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 4

def test_qsc_r1_required_result_qubits_negative_s1_4():
    """Negative-only coefficients: min bound determines result qubits."""
    quadratic = [[-1.0, 0.0], [0.0, -1.0]]
    linear = [-1.0, -1.0]
    offset = -1.0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 4

def test_qsc_r1_required_result_qubits_mixed_s1_5():
    """Mixed-sign coefficients: max of min/max bounds."""
    quadratic = [[1.0, -1.0], [-1.0, 1.0]]
    linear = [1.0, -1.0]
    offset = 0.0
    n = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    assert n == 3

def test_qsc_r1_required_result_qubits_zero_s1_6():
    """All-zero coefficients: minimum of 1 result qubit."""
    n = QuadraticFormGate.required_result_qubits([], [], 0.0)
    assert n == 1

def test_qsc_r1_required_result_qubits_static_on_quadratic_form_s1_7():
    """QuadraticForm.required_result_qubits delegates to QuadraticFormGate."""
    quadratic = [[0.5, 0.25], [0.25, -0.5]]
    linear = [0.125, 0.375]
    offset = -0.25
    assert QuadraticForm.required_result_qubits(quadratic, linear, offset) == QuadraticFormGate.required_result_qubits(quadratic, linear, offset)

def test_qsc_r1_validate_parameter_accepts_scalars_s1_8():
    """validate_parameter accepts int, float, numpy scalars, and ParameterExpression."""
    gate = QuadraticFormGate()
    assert gate.validate_parameter(1) == 1
    assert gate.validate_parameter(1.5) == 1.5
    assert gate.validate_parameter(np.int64(2)) == 2
    assert gate.validate_parameter(np.float64(2.5)) == 2.5
    p = Parameter('theta')
    assert gate.validate_parameter(p) is p

def test_qsc_r1_validate_parameter_accepts_sequences_s1_9():
    """validate_parameter accepts flat and nested sequences of valid scalars."""
    gate = QuadraticFormGate()
    flat = [1, 2.0, np.float64(3.0)]
    assert gate.validate_parameter(flat) == flat
    nested = [[1, 2.0], [3.0, 4]]
    assert gate.validate_parameter(nested) == nested
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert gate.validate_parameter(arr) is arr

def test_qsc_r1_validate_parameter_rejects_invalid_nested_s1_10():
    """validate_parameter raises CircuitError for invalid nested entries."""
    gate = QuadraticFormGate()
    with pytest.raises(CircuitError):
        gate.validate_parameter([['a', 'b'], ['c', 'd']])

def test_qsc_r1_validate_parameter_rejects_invalid_scalar_s1_11():
    """validate_parameter raises CircuitError for invalid scalar types."""
    gate = QuadraticFormGate()
    with pytest.raises(CircuitError):
        gate.validate_parameter('not-a-number')

def test_qsc_r1_quadratic_form_little_endian_false_s1_12():
    """little_endian=False reverses the result register ordering."""
    quadratic = [[0.5, 0.0], [0.0, -0.5]]
    linear = [0.25, 0.75]
    offset = 0.5
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf_le = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset, little_endian=True)
        qf_be = QuadraticForm(quadratic=quadratic, linear=linear, offset=offset, little_endian=False)
    U_le = Operator(qf_le).data
    U_be = Operator(qf_be).data
    np.testing.assert_allclose(U_le @ U_le.conj().T, np.eye(U_le.shape[0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_be @ U_be.conj().T, np.eye(U_be.shape[0]), rtol=1e-06, atol=1e-07)
    assert not np.allclose(U_le, U_be, rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_empty_s1_13():
    """QuadraticForm with no arguments defaults to a single input/result qubit."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        qf = QuadraticForm()
    gate = QuadraticFormGate()
    np.testing.assert_allclose(Operator(qf).data, Operator(gate).data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_mismatched_sizes_raises_s1_14():
    """Mismatched quadratic/linear sizes raise ValueError."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_r1_qform_gate_mismatched_sizes_raises_s1_15():
    """QuadraticFormGate raises ValueError on mismatched quadratic/linear sizes."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_r1_quadratic_form_parameterized_requires_num_result_qubits_s1_16():
    """Parameterized coefficients without num_result_qubits raise ValueError."""
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(linear=[theta])

def test_qsc_r1_qform_gate_label_and_name_s1_17():
    """QuadraticFormGate has the expected name and customizable label."""
    gate = QuadraticFormGate(linear=[1.0], label='my_qform')
    assert gate.name == 'QuadraticForm'
    assert gate.label == 'my_qform'
    default_gate = QuadraticFormGate(linear=[1.0])
    assert default_gate.label == 'Q(x)'

def test_qsc_r1_qform_gate_num_qubits_s1_18():
    """num_qubits equals num_input_qubits + num_result_qubits."""
    gate = QuadraticFormGate(quadratic=[[0.5, 0.25], [0.25, -0.5]], linear=[0.125, 0.375], offset=-0.25)
    assert gate.num_qubits == gate.num_input_qubits + gate.num_result_qubits

def test_qsc_r1_qform_gate_attributes_preserved_s1_19():
    """QuadraticFormGate stores quadratic, linear, offset attributes."""
    quadratic = [[0.5, 0.25], [0.25, -0.5]]
    linear = [0.125, 0.375]
    offset = -0.25
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    assert gate.quadratic == quadratic
    assert gate.linear == linear
    assert gate.offset == offset

def test_qsc_r1_qform_gate_defaults_s1_20():
    """QuadraticFormGate defaults: empty quadratic/linear, zero offset."""
    gate = QuadraticFormGate()
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0
    assert gate.num_input_qubits == 1

def test_qsc_r1_qform_gate_definition_qubit_count_s1_21():
    """The definition circuit has the same number of qubits as the gate."""
    gate = QuadraticFormGate(quadratic=[[0.5, 0.25], [0.25, -0.5]], linear=[0.125, 0.375], offset=-0.25)
    assert gate.definition.num_qubits == gate.num_qubits

def test_qsc_r1_qform_gate_zero_terms_skip_gates_s1_22():
    """Zero coefficients should not produce phase gates."""
    gate = QuadraticFormGate(quadratic=[[0.0, 0.0], [0.0, 0.0]], linear=[0.0, 0.0], offset=0.0)
    ops = gate.definition.count_ops()
    assert 'p' not in ops
    assert 'cp' not in ops
    assert 'mcp' not in ops

def test_qsc_r1_qform_gate_phase_roundtrip_s1_23():
    """Applying the gate and its inverse returns the identity."""
    quadratic = [[0.37, 0.73], [0.73, -0.37]]
    linear = [0.37, 0.73]
    offset = 0.73
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    U = Operator(gate).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qform_gate_definition_roundtrip_s1_24():
    """Gate definition can be converted to a gate and back with the same unitary."""
    quadratic = [[0.5, 0.25], [0.25, -0.5]]
    linear = [0.125, 0.375]
    offset = -0.25
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    U1 = Operator(gate).data
    U2 = Operator(gate.definition).data
    np.testing.assert_allclose(U1, U2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_quadratic_form_deprecation_warning_s1_25():
    """QuadraticForm emits a DeprecationWarning on construction."""
    with pytest.warns(DeprecationWarning):
        QuadraticForm(linear=[1.0], offset=0.0)

def test_qsc_r1_qform_gate_asymmetric_quadratic_matrix_s1_26():
    """Asymmetric quadratic matrix: only the symmetrized sum matters."""
    quadratic = [[0.0, 0.3], [0.7, 0.0]]
    linear = [0.0, 0.0]
    offset = 0.0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    sym = [[0.0, 0.5], [0.5, 0.0]]
    gate_sym = QuadraticFormGate(quadratic=sym, linear=linear, offset=offset)
    np.testing.assert_allclose(Operator(gate).data, Operator(gate_sym).data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qform_gate_diagonal_quadratic_equals_linear_s1_27():
    """Diagonal quadratic terms are equivalent to adding them to linear terms."""
    quadratic = [[0.5, 0.0], [0.0, -0.25]]
    linear = [0.125, 0.375]
    offset = 0.0
    gate = QuadraticFormGate(quadratic=quadratic, linear=linear, offset=offset)
    equiv_linear = [0.125 + 0.5, 0.375 - 0.25]
    gate_equiv = QuadraticFormGate(quadratic=None, linear=equiv_linear, offset=offset)
    np.testing.assert_allclose(Operator(gate).data, Operator(gate_equiv).data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qform_gate_qft_iqft_cancel_for_zero_form_s1_28():
    """For zero coefficients, QFT followed by IQFT is the identity on the result register."""
    gate = QuadraticFormGate(quadratic=[[0.0]], linear=[0.0], offset=0.0)
    U = Operator(gate).data
    np.testing.assert_allclose(U, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qform_gate_phase_gate_angles_s1_29():
    """Verify the exact phase angles used in the definition circuit."""
    linear = [0.5]
    offset = 0.0
    gate = QuadraticFormGate(num_result_qubits=2, linear=linear, offset=offset)
    cp_angles = []
    for inst in gate.definition.data:
        if inst.operation.name == 'cp':
            cp_angles.append(float(inst.operation.params[0]))
    assert len(cp_angles) == 2
    np.testing.assert_allclose(sorted(cp_angles), [np.pi / 4, np.pi / 2], rtol=1e-06, atol=1e-07)

def test_qsc_r1_qform_gate_offset_phase_angles_s1_30():
    """Verify the exact phase angles for offset terms."""
    offset = 0.5
    gate = QuadraticFormGate(num_result_qubits=2, linear=[0.0], offset=offset)
    p_angles = []
    for inst in gate.definition.data:
        if inst.operation.name == 'p':
            p_angles.append(float(inst.operation.params[0]))
    assert len(p_angles) == 2
    np.testing.assert_allclose(sorted(p_angles), [np.pi / 4, np.pi / 2], rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import math
import warnings
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import CircuitError, Parameter
from qiskit.circuit.gate import Gate
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector

def _phase_of_basis_state(qc: QuantumCircuit, n_input: int, n_result: int, x: int) -> float:
    """Return the phase (in radians) accumulated on |x>_input |0>_result.

    The quadratic form circuit maps |x>|0> -> exp(2*pi*i * f(x) / 2^n_result) |x>|0>.
    We extract the phase from the statevector amplitude of the basis state.
    """
    n = n_input + n_result
    sv = Statevector.from_int(x, dims=(2,) * n).evolve(qc)
    amp = sv.data[x]
    return float(np.angle(amp))

def _expected_phase_s2(f_val: float, n_result: int) -> float:
    return 2.0 * np.pi * f_val / 2 ** n_result

def _quadratic_value(quadratic, linear, offset, x_bits) -> float:
    """Evaluate f(x) = sum_{j,k} Q_{jk} x_j x_k + sum_j l_j x_j + offset."""
    n = len(x_bits)
    val = float(offset)
    if linear is not None:
        for j in range(n):
            val += float(linear[j]) * x_bits[j]
    if quadratic is not None:
        for j in range(n):
            for k in range(n):
                val += float(quadratic[j][k]) * x_bits[j] * x_bits[k]
    return val

def test_qsc_r2_quadratic_form_init_default_num_result_qubits_parameterized_raises_s2_1():
    """Line 116-124: parameterized data with num_result_qubits=None must raise ValueError."""
    theta = Parameter('theta')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(quadratic=[[theta, 0.0], [0.0, 1.0]], linear=[0.0, 0.0])
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(linear=[theta, 0.0])
        with pytest.raises(ValueError, match='may not be parameterized'):
            QuadraticForm(offset=theta)

def test_qsc_r2_quadratic_form_gate_validate_parameter_fallback_super_s2_2():
    """Line 321: validate_parameter falls through to super().validate_parameter for non-sequence."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(CircuitError):
        gate.validate_parameter('not_a_number')
    with pytest.raises(CircuitError):
        gate.validate_parameter({'a': 1})
    with pytest.raises(CircuitError):
        gate.validate_parameter(1.0 + 2j)

def test_qsc_r2_quadratic_form_gate_validate_parameter_valid_types_s2_3():
    """validate_parameter accepts scalars, 1D sequences, and 2D sequences of valid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]])
    assert gate.validate_parameter(1) == 1
    assert gate.validate_parameter(2.5) == 2.5
    assert gate.validate_parameter(np.int64(3)) == 3
    assert gate.validate_parameter(np.float64(4.5)) == 4.5
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta
    seq1 = [1, 2.0, np.int32(3)]
    assert gate.validate_parameter(seq1) == seq1
    seq2 = [[1, 2.0], [3, 4.0]]
    assert gate.validate_parameter(seq2) == seq2
    arr = np.array([1.0, 2.0])
    assert gate.validate_parameter(arr) is arr

def test_qsc_r2_quadratic_form_gate_validate_parameter_invalid_nested_s2_4():
    """validate_parameter raises CircuitError for nested sequences with invalid elements."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([['a', 'b'], ['c', 'd']])
    with pytest.raises(CircuitError, match='Invalid parameter type'):
        gate.validate_parameter([[1.0, 'bad'], [2.0, 3.0]])

def test_qsc_r2_quadratic_form_gate_mismatched_sizes_raises_s2_5():
    """Mismatching quadratic and linear sizes raise ValueError."""
    with pytest.raises(ValueError, match='Mismatching sizes'):
        QuadraticFormGate(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='Mismatching sizes'):
            QuadraticForm(quadratic=[[1.0, 0.0], [0.0, 1.0]], linear=[1.0])

def test_qsc_r2_quadratic_form_gate_empty_inputs_s2_6():
    """Empty quadratic/linear/offset produces a valid gate with 1 input qubit."""
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    U = Operator(qc).data
    overlap = abs(np.trace(U)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_quadratic_form_gate_parameterized_construction_s2_7():
    """QuadraticFormGate accepts ParameterExpression in quadratic/linear/offset."""
    theta = Parameter('theta')
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[theta, 0.0], [0.0, 1.0]], linear=[0.0, 0.0], offset=0.0)
    assert gate.num_qubits == 4
    defn = gate.definition
    assert defn is not None
    params = defn.parameters
    assert theta in params

def test_qsc_r2_quadratic_form_gate_definition_structure_s2_8():
    """_define produces a circuit with QFT, phase gates, and inverse QFT."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.5], [0.5, 2.0]], linear=[1.0, -1.0], offset=0.5)
    defn = gate.definition
    assert defn is not None
    assert defn.num_qubits == gate.num_qubits
    op_names = [inst.operation.name for inst in defn.data]
    assert any(('qft' in name.lower() for name in op_names))
    assert 'p' in op_names
    assert 'cp' in op_names or 'mcp' in op_names

def test_qsc_r2_quadratic_form_gate_validate_parameter_sequence_of_parameters_s2_9():
    """validate_parameter accepts sequences containing ParameterExpression."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]])
    theta = Parameter('theta')
    phi = Parameter('phi')
    seq = [theta, phi, 1.0]
    assert gate.validate_parameter(seq) == seq
    seq2 = [[theta, 0.0], [0.0, phi]]
    assert gate.validate_parameter(seq2) == seq2

def test_qsc_r2_quadratic_form_gate_validate_parameter_numpy_2d_s2_10():
    """validate_parameter accepts 2D numpy arrays of valid types."""
    gate = QuadraticFormGate(num_result_qubits=2, quadratic=[[1.0, 0.0], [0.0, 1.0]])
    arr = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert gate.validate_parameter(arr) is arr
