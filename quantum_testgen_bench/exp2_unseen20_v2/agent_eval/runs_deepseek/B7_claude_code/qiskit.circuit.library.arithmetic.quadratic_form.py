# Tests for qiskit.circuit.library.arithmetic.quadratic_form
"""Deterministic pytest suite for QuadraticForm and QuadraticFormGate."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from qiskit.circuit import Parameter, ParameterExpression, QuantumCircuit, CircuitError
from qiskit.circuit.library.arithmetic.quadratic_form import QuadraticForm, QuadraticFormGate
from qiskit.quantum_info import Operator, Statevector


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _quad_value(quadratic, linear, offset, xs):
    """Reference evaluation of x^T A x + x^T b + c."""
    x = np.asarray(xs, dtype=float)
    A = np.asarray(quadratic, dtype=float) if len(quadratic) else np.zeros((0, 0))
    b = np.asarray(linear, dtype=float) if len(linear) else np.zeros(0)
    val = float(offset)
    if A.size:
        val += float(x @ A @ x)
    if b.size:
        val += float(x @ b)
    return int(round(val))


def _input_label(bits, total_qubits):
    """Label with qubit j = bits[j]; leftmost char is the highest qubit index."""
    chars = ["0"] * total_qubits
    n = len(bits)
    for j, v in enumerate(bits):
        chars[total_qubits - 1 - j] = str(int(v))
    return "".join(chars), n


def _decode_result(state, n, m, little_endian):
    """Decode the two's-complement value stored in the result register."""
    total = n + m
    if little_endian:
        bits = [state[total - 1 - (n + i)] for i in range(m)]
    else:
        bits = [state[i] for i in range(m)]
    val = sum(int(b) << i for i, b in enumerate(bits))
    if val >= 2 ** (m - 1):
        val -= 2 ** m
    return val


def _result_state(circuit, bits, num_input_qubits, little_endian=True):
    label, _ = _input_label(bits, circuit.num_qubits)
    sv = Statevector.from_label(label).evolve(circuit)
    probs = sv.probabilities_dict()
    state = max(probs, key=lambda k: probs[k])
    n = num_input_qubits
    return state, n, circuit.num_qubits - n


# ---------------------------------------------------------------------------
# deprecation
# ---------------------------------------------------------------------------

def test_quadratic_form_is_deprecated():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        QuadraticForm(2, [[1, 1], [1, 1]], [1, 1], 1)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)


def test_gate_not_deprecated():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        QuadraticFormGate(2, [[1, 1], [1, 1]], [1, 1], 1)
    assert not any(issubclass(w.category, DeprecationWarning) for w in caught)


# ---------------------------------------------------------------------------
# input validation
# ---------------------------------------------------------------------------

def test_mismatched_sizes_form():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="Mismatching sizes"):
            QuadraticForm(3, [[1, 2], [3, 4]], [5, 6, 7], 0)


def test_mismatched_sizes_gate():
    with pytest.raises(ValueError, match="Mismatching sizes"):
        QuadraticFormGate(3, [[1, 2], [3, 4]], [5, 6, 7], 0)


def test_parameterized_quadratic_without_num_result_raises():
    param = Parameter("a")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="may not be parameterized"):
            QuadraticForm(None, [[param, 0], [0, 0]], [0, 0], 0)


def test_parameterized_linear_without_num_result_raises():
    param = Parameter("b")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="may not be parameterized"):
            QuadraticForm(None, [[0, 0], [0, 0]], [param, 0], 0)


def test_parameterized_offset_without_num_result_raises():
    param = Parameter("c")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="may not be parameterized"):
            QuadraticForm(None, [[0]], [0], param)


def test_parameterized_with_explicit_num_result_ok():
    param = Parameter("a")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qc = QuadraticForm(3, [[param, 0], [0, 0]], [param, 0], param)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2 + 3


# ---------------------------------------------------------------------------
# defaults / attributes
# ---------------------------------------------------------------------------

def test_gate_defaults():
    gate = QuadraticFormGate()
    assert gate.num_input_qubits == 1
    assert gate.num_result_qubits == 1
    assert gate.num_qubits == 2
    assert gate.quadratic == []
    assert gate.linear == []
    assert gate.offset == 0


def test_gate_attributes_preserved():
    quad = [[1, 2], [3, 4]]
    lin = [5, 6]
    gate = QuadraticFormGate(3, quad, lin, 7)
    assert gate.quadratic == quad
    assert gate.linear == lin
    assert gate.offset == 7
    assert gate.num_input_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 5


def test_gate_name_and_label():
    assert QuadraticFormGate().name == "QuadraticForm"
    assert QuadraticFormGate(label="hello").label == "hello"


def test_gate_deduces_result_qubits():
    gate = QuadraticFormGate(None, [[1, 0], [0, 1]], [1, 1], 1)
    assert gate.num_result_qubits == QuadraticFormGate.required_result_qubits(
        [[1, 0], [0, 1]], [1, 1], 1
    )


def test_form_register_names():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qc = QuadraticForm(3, [[1, 2], [3, 4]], [5, 6], 7)
    assert qc.name == "Q(x)"
    assert qc.num_qubits == 5


# ---------------------------------------------------------------------------
# required_result_qubits
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "quadratic,linear,offset,expected",
    [
        ([], [], 0, 1),
        ([[0, 0], [0, 0]], [0, 0], 0, 1),
        ([[1, 0], [0, 1]], [1, 1], 1, 4),
        ([[0, 0], [0, 0]], [0, 0], -1, 1),
        ([[0, 0], [0, 0]], [0, 0], 1, 2),
        ([[0, 0], [0, 0]], [0, 0], -2, 2),
        ([[0, 0], [0, 0]], [0, 0], 2, 3),
        ([[0, 0], [0, 0]], [0, 0], 3, 3),
        ([[0, 0], [0, 0]], [0, 0], 4, 4),
    ],
)
def test_required_result_qubits_values(quadratic, linear, offset, expected):
    assert QuadraticFormGate.required_result_qubits(quadratic, linear, offset) == expected


def test_required_result_qubits_delegation():
    quad = [[1, 2], [3, 4]]
    lin = [5, 6]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert QuadraticForm.required_result_qubits(quad, lin, 7) == (
            QuadraticFormGate.required_result_qubits(quad, lin, 7)
        )


def test_required_result_qubits_uses_magnitude():
    # A negative offset of large magnitude must still be representable.
    n_neg = QuadraticFormGate.required_result_qubits([], [], -5)
    n_pos = QuadraticFormGate.required_result_qubits([], [], 5)
    assert n_neg == n_pos


# ---------------------------------------------------------------------------
# validate_parameter
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "value",
    [5, 5.0, np.int64(3), np.float64(2.5), Parameter("x"), [1, 2], [[1, 2], [3, 4]]],
)
def test_validate_parameter_valid(value):
    gate = QuadraticFormGate(2, [[1, 1], [1, 1]], [1, 1], 1)
    assert gate.validate_parameter(value) is value


def test_validate_parameter_invalid_scalar():
    gate = QuadraticFormGate(2, [[1, 1], [1, 1]], [1, 1], 1)
    with pytest.raises(CircuitError, match="Invalid parameter type"):
        gate.validate_parameter("hello")


def test_validate_parameter_invalid_nested():
    gate = QuadraticFormGate(2, [[1, 1], [1, 1]], [1, 1], 1)
    with pytest.raises(CircuitError, match="Invalid parameter type"):
        gate.validate_parameter([[1, 2], ["a", 4]])


# ---------------------------------------------------------------------------
# definition structure
# ---------------------------------------------------------------------------

def test_definition_offset_only():
    gate = QuadraticFormGate(3, offset=1)
    ops = gate.definition.count_ops()
    assert ops.get("p", 0) == 3
    assert ops.get("qft") == 1
    assert ops.get("qft_dg") == 1


def test_definition_linear_only():
    gate = QuadraticFormGate(3, linear=[1, 1])
    ops = gate.definition.count_ops()
    assert ops.get("cp", 0) == 2 * 3
    assert ops.get("p", 0) == 0


def test_definition_quadratic_uses_mcp():
    gate = QuadraticFormGate(3, quadratic=[[0, 1], [1, 0]], linear=[0, 0])
    ops = gate.definition.count_ops()
    assert ops.get("mcphase", 0) == 3


def test_definition_zero_values_add_no_gates():
    gate = QuadraticFormGate(3, quadratic=[[0, 0], [0, 0]], linear=[0, 0], offset=0)
    ops = gate.definition.count_ops()
    assert ops.get("cp", 0) == 0
    assert ops.get("p", 0) == 0
    assert ops.get("mcphase", 0) == 0


# ---------------------------------------------------------------------------
# behavioral correctness (statevector)
# ---------------------------------------------------------------------------

_CASES = [
    ([[1, 2], [3, 4]], [5, 6], 7),
    ([[1, 0], [0, 1]], [1, 1], 0),
    ([[0, 1], [1, 0]], [0, 0], 0),
    ([[2, 0], [0, 3]], [-1, -2], -3),
    ([[0, 0], [0, 0]], [1, 2], 0),
]


@pytest.mark.parametrize("quadratic,linear,offset", _CASES)
def test_gate_statevector_values(quadratic, linear, offset):
    n_expected = QuadraticFormGate.required_result_qubits(quadratic, linear, offset)
    gate = QuadraticFormGate(n_expected, quadratic, linear, offset)
    n = gate.num_input_qubits
    m = gate.num_result_qubits
    for xs in np.ndindex(*(2,) * n):
        state, _, _ = _result_state(gate, xs, gate.num_input_qubits, little_endian=True)
        got = _decode_result(state, n, m, little_endian=True)
        expected = _quad_value(quadratic, linear, offset, xs) % (2 ** m)
        if expected >= 2 ** (m - 1):
            expected -= 2 ** m
        assert got == expected, (quadratic, linear, offset, xs, state)


def test_form_little_endian_statevector():
    quadratic, linear, offset = [[1, 2], [3, 4]], [5, 6], 7
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qc = QuadraticForm(3, quadratic, linear, offset, little_endian=True)
    n = 2
    m = qc.num_qubits - n
    for xs in np.ndindex(2, 2):
        state, _, _ = _result_state(qc, xs, 2, little_endian=True)
        got = _decode_result(state, n, m, little_endian=True)
        expected = _quad_value(quadratic, linear, offset, xs) % (2 ** m)
        if expected >= 2 ** (m - 1):
            expected -= 2 ** m
        assert got == expected


def test_form_big_endian_statevector():
    quadratic, linear, offset = [[1, 2], [3, 4]], [5, 6], 7
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qc = QuadraticForm(3, quadratic, linear, offset, little_endian=False)
    n = 2
    m = qc.num_qubits - n
    for xs in np.ndindex(2, 2):
        state, _, _ = _result_state(qc, xs, 2, little_endian=False)
        got = _decode_result(state, n, m, little_endian=False)
        expected = _quad_value(quadratic, linear, offset, xs) % (2 ** m)
        if expected >= 2 ** (m - 1):
            expected -= 2 ** m
        assert got == expected


def test_form_matches_gate_statevector():
    quadratic, linear, offset = [[1, 2], [3, 4]], [5, 6], 7
    gate = QuadraticFormGate(3, quadratic, linear, offset)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qc = QuadraticForm(3, quadratic, linear, offset, little_endian=True)
    for xs in np.ndindex(2, 2):
        label, _ = _input_label(xs, 5)
        sv_gate = Statevector.from_label(label).evolve(gate)
        sv_form = Statevector.from_label(label).evolve(qc)
        assert sv_gate.equiv(sv_form)


def test_form_linear_only_is_diagonal():
    # No quadratic terms -> the circuit only applies diagonal phases.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qc = QuadraticForm(2, linear=[1, 1], offset=0)
    assert qc.count_ops().get("mcphase", 0) == 0


def test_negative_values_twos_complement():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qc = QuadraticForm(3, offset=-4)
    state, n, m = _result_state(qc, [], 1, little_endian=True)
    assert _decode_result(state, n, m, little_endian=True) == -4


def test_np_array_inputs():
    quad = np.array([[1, 2], [3, 4]])
    lin = np.array([5, 6])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qc = QuadraticForm(3, quad, lin, 7)
    assert qc.num_qubits == 2 + 3
