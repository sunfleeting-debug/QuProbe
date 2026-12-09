"""Tests for qiskit.circuit.library.data_preparation.state_preparation."""

import math

import numpy as np
import pytest

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.state_preparation import (
    StatePreparation,
    UniformSuperpositionGate,
    _EPS,
)
from qiskit.circuit.library.standard_gates import HGate, XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, Statevector


# ---------------------------------------------------------------------------
# Construction / metadata
# ---------------------------------------------------------------------------
def test_basic_vector_construction():
    sp = StatePreparation([1, 0])
    assert sp.name == "state_preparation"
    assert sp.label == "State Preparation"
    assert sp.num_qubits == 1
    assert sp.params == [1 + 0j, 0j]
    assert sp._from_label is False
    assert sp._from_int is False
    assert sp._inverse is False
    assert sp._params_arg == [1, 0]


def test_global_eps_value():
    assert _EPS == 1e-10


def test_superposition_amplitudes():
    sp = StatePreparation([1 / math.sqrt(2), 1 / math.sqrt(2)])
    sv = Statevector(sp.definition)
    assert np.allclose(sv.data, [1 / math.sqrt(2), 1 / math.sqrt(2)])


def test_definition_matches_operator():
    sp = StatePreparation([0.5, 0.5, 0.5, 0.5])
    assert np.allclose(Operator(sp).data, Operator(sp.definition).data)


def test_custom_label():
    sp = StatePreparation([1, 0], label="my_prep")
    assert sp.label == "my_prep"


def test_statevector_input():
    sv_in = Statevector([0, 1])
    sp = StatePreparation(sv_in)
    assert sp.num_qubits == 1
    assert np.allclose(Statevector(sp.definition).data, [0, 1])


def test_num_qubits_with_vector_raises():
    with pytest.raises(QiskitError, match="only be used when params is an integer"):
        StatePreparation([1, 0], num_qubits=2)


def test_num_qubits_with_string_raises():
    with pytest.raises(QiskitError, match="only be used when params is an integer"):
        StatePreparation("01", num_qubits=2)


def test_num_qubits_with_statevector_raises():
    with pytest.raises(QiskitError):
        StatePreparation(Statevector([1, 0]), num_qubits=2)


def test_unnormalized_raises():
    with pytest.raises(QiskitError, match="Sum of amplitudes-squared is not 1"):
        StatePreparation([1, 1])


def test_normalize_flag():
    sp = StatePreparation([1, 1], normalize=True)
    assert np.allclose(Statevector(sp.definition).data, [1 / math.sqrt(2)] * 2)
    assert np.allclose(sp.params, [1 / math.sqrt(2)] * 2)


def test_normalize_false_explicit_raises():
    with pytest.raises(QiskitError):
        StatePreparation([1, 2], normalize=False)


def test_near_normalized_within_eps_allowed():
    v = np.array([1.0, _EPS / 2])
    sp = StatePreparation(list(v))
    assert sp.num_qubits == 1


def test_non_power_of_two_length_raises():
    with pytest.raises(QiskitError, match="not a positive power of 2"):
        StatePreparation([1, 0, 0])


def test_zero_length_raises():
    with pytest.raises(QiskitError):
        StatePreparation([])


# ---------------------------------------------------------------------------
# Integer-based preparation
# ---------------------------------------------------------------------------
def test_int_preparation():
    sp = StatePreparation(5)
    assert sp._from_int is True
    assert sp.num_qubits == 3
    sv = Statevector(sp.definition)
    assert np.allclose(sv.data, np.eye(8)[0b101])


def test_int_with_num_qubits():
    sp = StatePreparation(3, num_qubits=5)
    assert sp.num_qubits == 5
    sv = Statevector(sp.definition)
    assert np.allclose(sv.data, np.eye(32)[0b00011])


def test_int_too_large_for_num_qubits_raises():
    sp = StatePreparation(0b1111, num_qubits=3)
    with pytest.raises(QiskitError, match="exceeds the"):
        sp.definition


def test_int_zero_with_num_qubits():
    sp = StatePreparation(0, num_qubits=1)
    assert sp.num_qubits == 1
    assert np.allclose(Statevector(sp.definition).data, [1, 0])


def test_int_zero_without_num_qubits_raises():
    # log2(0) is undefined, so a bare int 0 has no inferable qubit count
    with pytest.raises(ValueError):
        StatePreparation(0)


def test_int_zero_multiqubit():
    sp = StatePreparation(0, num_qubits=4)
    assert sp.num_qubits == 4
    assert np.allclose(Statevector(sp.definition).data, np.eye(16)[0])


def test_int_one():
    sp = StatePreparation(1)
    assert sp.num_qubits == 1
    assert np.allclose(Statevector(sp.definition).data, [0, 1])


# ---------------------------------------------------------------------------
# Label-based preparation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "label,expected",
    [
        ("0", [1, 0]),
        ("1", [0, 1]),
        ("+", [1 / math.sqrt(2), 1 / math.sqrt(2)]),
        ("-", [1 / math.sqrt(2), -1 / math.sqrt(2)]),
        ("r", [1 / math.sqrt(2), 1j / math.sqrt(2)]),
        ("l", [1 / math.sqrt(2), -1j / math.sqrt(2)]),
    ],
)
def test_label_single_qubit(label, expected):
    sp = StatePreparation(label)
    assert sp._from_label is True
    assert sp.num_qubits == 1
    assert np.allclose(Statevector(sp.definition).data, expected)


def test_label_multi_qubit_reversed_order():
    sp = StatePreparation("01")
    assert sp.num_qubits == 2
    assert np.allclose(Statevector(sp.definition).data, np.eye(4)[1])


def test_label_multi_qubit_10():
    sp = StatePreparation("10")
    assert np.allclose(Statevector(sp.definition).data, np.eye(4)[2])


def test_label_uses_expected_gates():
    sp = StatePreparation("1")
    ops = sp.definition.data
    assert len(ops) == 1
    assert isinstance(ops[0].operation, XGate)

    sp = StatePreparation("+")
    assert isinstance(sp.definition.data[0].operation, HGate)

    sp = StatePreparation("-")
    names = [inst.operation.name for inst in sp.definition.data]
    assert names == ["x", "h"]

    sp = StatePreparation("r")
    names = [inst.operation.name for inst in sp.definition.data]
    assert names == ["h", "s"]

    sp = StatePreparation("l")
    names = [inst.operation.name for inst in sp.definition.data]
    assert names == ["h", "sdg"]


# ---------------------------------------------------------------------------
# inverse
# ---------------------------------------------------------------------------
def test_inverse_name_and_label():
    sp = StatePreparation([1, 0], inverse=True)
    assert sp.name == "state_preparation_dg"
    assert sp.label == "State Preparation Dg"
    assert sp._inverse is True


def test_inverse_custom_label():
    sp = StatePreparation([1, 0], inverse=True, label="foo")
    assert sp.label == "foo Dg"


def test_inverse_from_label():
    sp = StatePreparation("+")
    inv = sp.inverse()
    assert inv.name == "state_preparation_dg"
    assert np.allclose(Operator(inv.definition).data, Operator(sp.definition).data.conj().T)


def test_inverse_vector_roundtrip():
    amps = np.array([0.5, 0.5, 0.5, -0.5])
    sp = StatePreparation(list(amps))
    inv = sp.inverse()
    assert np.allclose(Operator(inv.definition).data, Operator(sp.definition).data.conj().T)


def test_inverse_of_inverse():
    sp = StatePreparation([1, 0])
    twice = sp.inverse().inverse()
    assert twice._inverse is False
    assert np.allclose(Operator(twice.definition).data, Operator(sp.definition).data)


def test_inverse_label_propagation():
    sp = StatePreparation("1", label="xy")
    inv = sp.inverse()
    assert inv.label == "xy Dg"


def test_inverse_default_label_new_object_default_label():
    sp = StatePreparation("1")
    inv = sp.inverse()
    assert inv.label == "State Preparation Dg"


def test_inverse_int_preserves_num_qubits():
    sp = StatePreparation(3, num_qubits=5)
    inv = sp.inverse()
    assert inv.num_qubits == 5


def test_inverse_from_int_definition_same():
    sp = StatePreparation(3)
    inv = sp.inverse()
    assert np.allclose(Operator(sp.definition).data, Operator(inv.definition).data)


# ---------------------------------------------------------------------------
# validate_parameter
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("p", ["0", "1", "+", "-", "l", "r"])
def test_validate_parameter_valid_strings(p):
    sp = StatePreparation([1, 0])
    assert sp.validate_parameter(p) == p


def test_validate_parameter_invalid_string():
    sp = StatePreparation([1, 0])
    with pytest.raises(CircuitError, match="invalid param label"):
        sp.validate_parameter("z")


def test_validate_parameter_numeric():
    sp = StatePreparation([1, 0])
    assert sp.validate_parameter(3) == complex(3)
    assert sp.validate_parameter(1.5) == complex(1.5)
    assert sp.validate_parameter(1 + 2j) == complex(1 + 2j)


def test_validate_parameter_numpy_scalar():
    sp = StatePreparation([1, 0])
    assert sp.validate_parameter(np.float64(2.5)) == complex(2.5)
    assert sp.validate_parameter(np.int32(7)) == complex(7)


def test_validate_parameter_invalid_type():
    sp = StatePreparation([1, 0])
    with pytest.raises(CircuitError, match="invalid param type"):
        sp.validate_parameter([1, 2])


# ---------------------------------------------------------------------------
# broadcast_arguments / repeat
# ---------------------------------------------------------------------------
def test_broadcast_arguments_ok():
    sp = StatePreparation([1, 0, 0, 0])
    qr = QuantumRegister(2, "q")
    result = list(sp.broadcast_arguments([qr], []))
    assert len(result) == 1
    flat, cargs = result[0]
    assert flat == list(qr)
    assert cargs == []


def test_broadcast_arguments_wrong_count():
    sp = StatePreparation([1, 0])
    qr = QuantumRegister(3, "q")
    with pytest.raises(QiskitError, match="expects 1"):
        list(sp.broadcast_arguments([qr], []))


def test_return_repeat():
    sp = StatePreparation([1, 0])
    rep = sp._return_repeat(3)
    assert rep.name == "state_preparation*3"
    assert rep.num_qubits == 1
    assert rep.params == []


# ---------------------------------------------------------------------------
# Circuit usage
# ---------------------------------------------------------------------------
def test_append_to_circuit():
    qc = QuantumCircuit(2)
    sp = StatePreparation([1, 0, 0, 0])
    qc.append(sp, [0, 1])
    assert np.allclose(Statevector(qc).data, np.eye(4)[0])


def test_initialize_equivalent():
    qc = QuantumCircuit(1)
    qc.initialize([0, 1])
    assert np.allclose(Statevector(qc).data, [0, 1])


# ---------------------------------------------------------------------------
# UniformSuperpositionGate
# ---------------------------------------------------------------------------
def test_usp_default():
    g = UniformSuperpositionGate()
    assert g.name == "USup"
    assert g.num_qubits == 1
    assert g.params == [2]


def test_usp_power_of_two_definition():
    g = UniformSuperpositionGate(4)
    assert g.num_qubits == 2
    names = [inst.operation.name for inst in g.definition.data]
    assert names == ["h", "h"]
    assert np.allclose(Statevector(g.definition).data, [0.5] * 4)


def test_usp_amplitudes_non_power_of_two():
    for m in [3, 5, 6, 7, 9, 11, 13]:
        g = UniformSuperpositionGate(m)
        sv = Statevector(g.definition).data
        expected = np.zeros(2 ** g.num_qubits, dtype=complex)
        expected[:m] = 1 / math.sqrt(m)
        assert np.allclose(sv, expected), f"failed for M={m}"


def test_usp_explicit_num_qubits():
    g = UniformSuperpositionGate(3, num_qubits=3)
    assert g.num_qubits == 3
    sv = Statevector(g.definition).data
    expected = np.zeros(8, dtype=complex)
    expected[:3] = 1 / math.sqrt(3)
    assert np.allclose(sv, expected)


def test_usp_num_qubits_too_small():
    with pytest.raises(ValueError, match="greater than or equal to log2"):
        UniformSuperpositionGate(9, num_qubits=3)


def test_usp_num_qubits_not_int():
    with pytest.raises(ValueError, match="greater than or equal to log2"):
        UniformSuperpositionGate(3, num_qubits=2.5)


@pytest.mark.parametrize("m", [0, 1, -5])
def test_usp_invalid_num_states(m):
    with pytest.raises(ValueError, match="greater than 1"):
        UniformSuperpositionGate(m)


def test_usp_unitary_and_norm():
    g = UniformSuperpositionGate(5)
    op = Operator(g.definition)
    assert op.is_unitary()


def test_usp_larger_values():
    g = UniformSuperpositionGate(31)
    sv = Statevector(g.definition).data
    expected = np.zeros(32, dtype=complex)
    expected[:31] = 1 / math.sqrt(31)
    assert np.allclose(sv, expected)


def test_usp_even_value():
    g = UniformSuperpositionGate(6)
    sv = Statevector(g.definition).data
    expected = np.zeros(8, dtype=complex)
    expected[:6] = 1 / math.sqrt(6)
    assert np.allclose(sv, expected)


# ---------------------------------------------------------------------------
# Additional refinements / edge cases
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "value,expected_qubits",
    [(2, 2), (3, 2), (4, 3), (5, 3), (7, 3), (8, 4), (15, 4)],
)
def test_int_num_qubits_inference(value, expected_qubits):
    # num_qubits == floor(log2(value)) + 1
    assert StatePreparation(value).num_qubits == expected_qubits


def test_int_definition_single_x_for_power_of_two():
    sp = StatePreparation(2)
    names = [(inst.operation.name, tuple(q._index for q in inst.qubits)) for inst in sp.definition.data]
    assert names == [("x", (1,))]


def test_label_inverse_definition_gates():
    sp = StatePreparation("r")  # H then S
    inv = sp.inverse()
    names = [inst.operation.name for inst in inv.definition.data]
    assert names == ["sdg", "h"]


def test_validate_parameter_bool_is_int_subclass():
    sp = StatePreparation([1, 0])
    assert sp.validate_parameter(True) == complex(1)
    assert sp.validate_parameter(False) == complex(0)


def test_repeat_name_uses_exponent():
    sp = StatePreparation([1, 0, 0, 0])
    rep = sp._return_repeat(2.5)
    assert rep.name == "state_preparation*2.5"
    assert rep.num_qubits == 2


def test_usp_params_and_num_qubits_relation():
    g = UniformSuperpositionGate(9)
    assert g.params == [9]
    assert g.num_qubits == math.ceil(math.log2(9))


def test_usp_explicit_matching_num_qubits_equal():
    # num_qubits == log2(M) exactly is allowed (need int check)
    with pytest.raises(ValueError):
        UniformSuperpositionGate(4, num_qubits=1)  # log2(4)=2 > 1 not allowed
    g = UniformSuperpositionGate(4, num_qubits=2)
    assert g.num_qubits == 2


def test_usp_non_power_of_two_has_controlled_gates():
    g = UniformSuperpositionGate(5)  # binary 101 -> l_value [0, 2]
    names = [inst.operation.name for inst in g.definition.data]
    assert "ry" in names
    assert "ch" in names or "cry" in names


def test_stateprep_isinstance_gate():
    from qiskit.circuit.gate import Gate

    assert isinstance(StatePreparation([1, 0]), Gate)
    assert isinstance(UniformSuperpositionGate(3), Gate)


def test_definition_param_roundtrip_complex_normalization():
    sp = StatePreparation([1 / math.sqrt(3), np.sqrt(2 / 3) * 1j])
    sv = Statevector(sp.definition).data
    assert np.allclose(np.abs(sv) ** 2, [1 / 3, 2 / 3])
