import math
import numpy as np
import pytest

from qiskit.circuit.library.data_preparation.state_preparation import (
    StatePreparation,
    UniformSuperpositionGate,
)
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Statevector
from qiskit.quantum_info.operators import Operator


# ---------------------------------------------------------------------------
# StatePreparation: construction from labels
# ---------------------------------------------------------------------------

def test_state_preparation_from_label_basic():
    sp = StatePreparation("01")
    assert sp.num_qubits == 2
    assert sp.name == "state_preparation"
    assert sp.label == "State Preparation"


def test_state_preparation_from_label_all_symbols():
    sp = StatePreparation("01+-lr")
    assert sp.num_qubits == 6
    # definition should be a QuantumCircuit
    assert isinstance(sp.definition, QuantumCircuit)
    assert sp.definition.num_qubits == 6


def test_state_preparation_from_label_inverse():
    sp = StatePreparation("01", inverse=True)
    assert sp.name == "state_preparation_dg"
    assert sp.label == "State Preparation Dg"


def test_state_preparation_from_label_custom_label():
    sp = StatePreparation("01", label="my_label")
    assert sp.label == "my_label"
    sp_inv = StatePreparation("01", inverse=True, label="my_label")
    assert sp_inv.label == "my_label Dg"


def test_state_preparation_from_label_num_qubits_error():
    with pytest.raises(QiskitError):
        StatePreparation("01", num_qubits=3)


# ---------------------------------------------------------------------------
# StatePreparation: construction from integer
# ---------------------------------------------------------------------------

def test_state_preparation_from_int_basic():
    sp = StatePreparation(3)
    # 3 -> binary "11" -> 2 qubits
    assert sp.num_qubits == 2


def test_state_preparation_from_int_with_num_qubits():
    sp = StatePreparation(3, num_qubits=4)
    assert sp.num_qubits == 4


def test_state_preparation_from_int_one():
    sp = StatePreparation(1)
    assert sp.num_qubits == 1


def test_state_preparation_from_int_too_many_bits():
    # 7 needs 3 bits, but we force 2 qubits
    sp = StatePreparation(7, num_qubits=2)
    with pytest.raises(QiskitError):
        sp.definition


# ---------------------------------------------------------------------------
# StatePreparation: construction from vector
# ---------------------------------------------------------------------------

def test_state_preparation_from_vector():
    vec = np.array([1, 0, 0, 0], dtype=complex)
    sp = StatePreparation(vec)
    assert sp.num_qubits == 2


def test_state_preparation_from_vector_not_normalized():
    vec = np.array([1, 1, 0, 0], dtype=complex)
    with pytest.raises(QiskitError):
        StatePreparation(vec)


def test_state_preparation_from_vector_normalize():
    vec = np.array([1, 1, 0, 0], dtype=complex)
    sp = StatePreparation(vec, normalize=True)
    assert sp.num_qubits == 2


def test_state_preparation_from_vector_bad_length():
    vec = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(QiskitError):
        StatePreparation(vec)


def test_state_preparation_from_statevector():
    sv = Statevector([1, 0, 0, 0])
    sp = StatePreparation(sv)
    assert sp.num_qubits == 2


def test_state_preparation_from_vector_num_qubits_error():
    vec = np.array([1, 0, 0, 0], dtype=complex)
    with pytest.raises(QiskitError):
        StatePreparation(vec, num_qubits=2)


# ---------------------------------------------------------------------------
# StatePreparation: inverse
# ---------------------------------------------------------------------------

def test_state_preparation_inverse_returns_new_object():
    sp = StatePreparation("01")
    inv = sp.inverse()
    assert isinstance(inv, StatePreparation)
    assert inv is not sp
    assert inv._inverse is True
    assert sp._inverse is False


def test_state_preparation_inverse_twice():
    sp = StatePreparation("01")
    inv = sp.inverse().inverse()
    assert inv._inverse is False


def test_state_preparation_inverse_from_int_keeps_num_qubits():
    sp = StatePreparation(3, num_qubits=4)
    inv = sp.inverse()
    assert inv.num_qubits == 4


def test_state_preparation_inverse_custom_label():
    sp = StatePreparation("01", label="custom")
    inv = sp.inverse()
    assert inv.label == "custom Dg"


# ---------------------------------------------------------------------------
# StatePreparation: broadcast_arguments
# ---------------------------------------------------------------------------

def test_state_preparation_broadcast_arguments_ok():
    sp = StatePreparation("01")
    q = QuantumRegister(2, "q")
    qargs = [[q[0], q[1]]]
    result = list(sp.broadcast_arguments(qargs, []))
    assert len(result) == 1
    flat_qargs, cargs = result[0]
    assert flat_qargs == [q[0], q[1]]
    assert cargs == []


def test_state_preparation_broadcast_arguments_wrong_count():
    sp = StatePreparation("01")
    q = QuantumRegister(3, "q")
    qargs = [[q[0], q[1], q[2]]]
    with pytest.raises(QiskitError):
        list(sp.broadcast_arguments(qargs, []))


# ---------------------------------------------------------------------------
# StatePreparation: validate_parameter
# ---------------------------------------------------------------------------

def test_state_preparation_validate_parameter_valid_labels():
    sp = StatePreparation("01")
    for label in ["0", "1", "+", "-", "l", "r"]:
        assert sp.validate_parameter(label) == label


def test_state_preparation_validate_parameter_invalid_label():
    sp = StatePreparation("01")
    with pytest.raises(CircuitError):
        sp.validate_parameter("x")


def test_state_preparation_validate_parameter_numbers():
    sp = StatePreparation("01")
    assert sp.validate_parameter(1) == complex(1)
    assert sp.validate_parameter(1.5) == complex(1.5)
    assert sp.validate_parameter(1 + 2j) == complex(1 + 2j)
    assert sp.validate_parameter(np.float64(2.0)) == complex(2.0)


def test_state_preparation_validate_parameter_invalid_type():
    sp = StatePreparation("01")
    with pytest.raises(CircuitError):
        sp.validate_parameter([1, 2])


# ---------------------------------------------------------------------------
# StatePreparation: _return_repeat
# ---------------------------------------------------------------------------

def test_state_preparation_return_repeat():
    sp = StatePreparation("01")
    rep = sp._return_repeat(2)
    assert rep.name == "state_preparation*2"
    assert rep.num_qubits == sp.num_qubits


# ---------------------------------------------------------------------------
# StatePreparation: definition correctness
# ---------------------------------------------------------------------------

def test_state_preparation_definition_from_label():
    sp = StatePreparation("1")
    assert isinstance(sp.definition, QuantumCircuit)
    assert sp.definition.num_qubits == 1


def test_state_preparation_definition_from_int():
    sp = StatePreparation(1)
    assert isinstance(sp.definition, QuantumCircuit)
    assert sp.definition.num_qubits == 1


def test_state_preparation_definition_from_vector():
    vec = np.array([1, 0], dtype=complex)
    sp = StatePreparation(vec)
    assert isinstance(sp.definition, QuantumCircuit)
    assert sp.definition.num_qubits == 1


def test_state_preparation_definition_inverse():
    sp = StatePreparation("1", inverse=True)
    assert isinstance(sp.definition, QuantumCircuit)


# ---------------------------------------------------------------------------
# UniformSuperpositionGate
# ---------------------------------------------------------------------------

def test_uniform_superposition_gate_default():
    gate = UniformSuperpositionGate()
    assert gate.name == "USup"
    assert gate.num_qubits == 1
    assert gate.params == [2]


def test_uniform_superposition_gate_power_of_two():
    gate = UniformSuperpositionGate(4)
    assert gate.num_qubits == 2
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 2


def test_uniform_superposition_gate_non_power_of_two():
    gate = UniformSuperpositionGate(3)
    assert gate.num_qubits == 2
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 2


def test_uniform_superposition_gate_with_num_qubits():
    gate = UniformSuperpositionGate(3, num_qubits=3)
    assert gate.num_qubits == 3


def test_uniform_superposition_gate_invalid_num_superpos_states():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(1)
    with pytest.raises(ValueError):
        UniformSuperpositionGate(0)
    with pytest.raises(ValueError):
        UniformSuperpositionGate(-1)


def test_uniform_superposition_gate_invalid_num_qubits():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(8, num_qubits=2)


def test_uniform_superposition_gate_num_qubits_not_int():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(4, num_qubits=2.5)


def test_uniform_superposition_gate_definition_power_of_two():
    gate = UniformSuperpositionGate(8)
    assert gate.num_qubits == 3
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 3


def test_uniform_superposition_gate_definition_non_power_of_two():
    gate = UniformSuperpositionGate(5)
    assert gate.num_qubits == 3
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 3


def test_uniform_superposition_gate_definition_large():
    gate = UniformSuperpositionGate(6)
    assert gate.num_qubits == 3
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 3