# === Segment 0 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Statevector
from qiskit.quantum_info.operators import Operator
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation, UniformSuperpositionGate

def test_state_preparation_from_label_basic_s0_1():
    """Constructing from a bit-string label sets num_qubits to len(label)."""
    sp = StatePreparation('01')
    assert sp.num_qubits == 2
    assert sp.name == 'state_preparation'
    assert sp.label == 'State Preparation'
    assert sp.params == ['0', '1']

def test_state_preparation_from_label_all_symbols_s0_2():
    """All supported label symbols should be accepted."""
    label = '01+-lr'
    sp = StatePreparation(label)
    assert sp.num_qubits == len(label)
    assert sp.params == list(label)

def test_state_preparation_from_label_definition_is_circuit_s0_3():
    """The definition of a label-based StatePreparation is a QuantumCircuit."""
    sp = StatePreparation('10')
    definition = sp.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == 2

def test_state_preparation_from_label_inverse_s0_4():
    """Inverse flag flips the name and label."""
    sp = StatePreparation('10', inverse=True)
    assert sp.name == 'state_preparation_dg'
    assert sp.label == 'State Preparation Dg'

def test_state_preparation_custom_label_s0_5():
    sp = StatePreparation('10', label='my_label')
    assert sp.label == 'my_label'
    sp_dg = StatePreparation('10', inverse=True, label='my_label')
    assert sp_dg.label == 'my_label Dg'

def test_state_preparation_from_int_default_num_qubits_s0_6():
    """Integer params infer num_qubits when not provided."""
    sp = StatePreparation(3)
    assert sp.num_qubits == 2
    assert sp.params == [3]

def test_state_preparation_from_int_explicit_num_qubits_s0_7():
    sp = StatePreparation(3, num_qubits=4)
    assert sp.num_qubits == 4

def test_state_preparation_from_int_definition_s0_8():
    sp = StatePreparation(2, num_qubits=2)
    definition = sp.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == 2

def test_state_preparation_from_int_too_many_bits_raises_s0_9():
    """An integer that needs more bits than num_qubits should raise."""
    sp = StatePreparation(7, num_qubits=2)
    with pytest.raises(QiskitError):
        _ = sp.definition

def test_state_preparation_from_amplitudes_s0_10():
    """A normalized amplitude vector should be accepted."""
    amps = np.array([1, 0, 0, 0], dtype=complex)
    sp = StatePreparation(amps)
    assert sp.num_qubits == 2
    assert isinstance(sp.definition, QuantumCircuit)

def test_state_preparation_from_amplitudes_unnormalized_raises_s0_11():
    amps = np.array([1, 1, 0, 0], dtype=complex)
    with pytest.raises(QiskitError):
        StatePreparation(amps)

def test_state_preparation_from_amplitudes_normalize_s0_12():
    """normalize=True should rescale the amplitudes."""
    amps = np.array([1, 1, 0, 0], dtype=complex)
    sp = StatePreparation(amps, normalize=True)
    assert sp.num_qubits == 2
    stored = np.asarray(sp.params)
    assert math.isclose(np.linalg.norm(stored), 1.0, abs_tol=1e-10)

def test_state_preparation_from_statevector_s0_13():
    """A Statevector input should be accepted and converted to data."""
    sv = Statevector([1, 0, 0, 0])
    sp = StatePreparation(sv)
    assert sp.num_qubits == 2

def test_state_preparation_num_qubits_with_non_int_raises_s0_14():
    """num_qubits is only allowed when params is an integer."""
    amps = np.array([1, 0], dtype=complex)
    with pytest.raises(QiskitError):
        StatePreparation(amps, num_qubits=1)

def test_state_preparation_bad_length_raises_s0_15():
    """A vector whose length is not a power of 2 should raise."""
    amps = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(QiskitError):
        StatePreparation(amps)

def test_state_preparation_inverse_roundtrip_s0_16():
    sp = StatePreparation('10')
    sp_dg = sp.inverse()
    assert sp_dg.name == 'state_preparation_dg'
    sp_back = sp_dg.inverse()
    assert sp_back.name == 'state_preparation'

def test_state_preparation_inverse_from_int_preserves_num_qubits_s0_17():
    sp = StatePreparation(3, num_qubits=4)
    sp_dg = sp.inverse()
    assert sp_dg.num_qubits == 4

def test_state_preparation_broadcast_arguments_ok_s0_18():
    sp = StatePreparation('10')
    q = QuantumRegister(2, 'q')
    qargs = [[q[0], q[1]]]
    results = list(sp.broadcast_arguments(qargs, []))
    assert len(results) == 1
    flat_qargs, cargs = results[0]
    assert flat_qargs == [q[0], q[1]]
    assert cargs == []

def test_state_preparation_broadcast_arguments_wrong_count_raises_s0_19():
    sp = StatePreparation('10')
    q = QuantumRegister(3, 'q')
    qargs = [[q[0], q[1], q[2]]]
    with pytest.raises(QiskitError):
        list(sp.broadcast_arguments(qargs, []))

@pytest.mark.parametrize('label', ['0', '1', '+', '-', 'l', 'r'])
def test_state_preparation_validate_parameter_valid_labels_s0_20(label):
    sp = StatePreparation('0')
    assert sp.validate_parameter(label) == label

def test_state_preparation_validate_parameter_invalid_label_raises_s0_21():
    sp = StatePreparation('0')
    with pytest.raises(CircuitError):
        sp.validate_parameter('x')

def test_state_preparation_validate_parameter_numeric_s0_22():
    sp = StatePreparation('0')
    assert sp.validate_parameter(1) == complex(1)
    assert sp.validate_parameter(1.5) == complex(1.5)
    assert sp.validate_parameter(1 + 2j) == complex(1 + 2j)
    assert sp.validate_parameter(np.float64(2.0)) == complex(2.0)

def test_state_preparation_validate_parameter_invalid_type_raises_s0_23():
    sp = StatePreparation('0')
    with pytest.raises(CircuitError):
        sp.validate_parameter([1, 2, 3])

def test_state_preparation_return_repeat_s0_24():
    sp = StatePreparation('10')
    repeated = sp._return_repeat(2)
    assert repeated.name == 'state_preparation*2'
    assert repeated.num_qubits == sp.num_qubits

def test_state_preparation_label_produces_expected_statevector_s0_25():
    """|10> label should produce the basis state |10>."""
    sp = StatePreparation('10')
    qc = QuantumCircuit(2)
    qc.append(sp, [0, 1])
    sv = Statevector(qc)
    expected = Statevector([0, 0, 1, 0])
    assert sv.equiv(expected)

def test_state_preparation_amplitudes_produces_expected_statevector_s0_26():
    """A simple amplitude vector should be prepared correctly."""
    amps = np.array([1, 0, 0, 0], dtype=complex)
    sp = StatePreparation(amps)
    qc = QuantumCircuit(2)
    qc.append(sp, [0, 1])
    sv = Statevector(qc)
    assert sv.equiv(Statevector(amps))

def test_state_preparation_inverse_undoes_preparation_s0_27():
    """Applying StatePreparation then its inverse should return to |00>."""
    sp = StatePreparation('10')
    sp_dg = sp.inverse()
    qc = QuantumCircuit(2)
    qc.append(sp, [0, 1])
    qc.append(sp_dg, [0, 1])
    sv = Statevector(qc)
    assert sv.equiv(Statevector([1, 0, 0, 0]))

def test_uniform_superposition_default_s0_28():
    gate = UniformSuperpositionGate()
    assert gate.name == 'USup'
    assert gate.num_qubits == 1
    assert gate.params == [2]

def test_uniform_superposition_power_of_two_s0_29():
    gate = UniformSuperpositionGate(4)
    assert gate.num_qubits == 2
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 2

def test_uniform_superposition_non_power_of_two_s0_30():
    gate = UniformSuperpositionGate(3)
    assert gate.num_qubits == 2
    assert isinstance(gate.definition, QuantumCircuit)

def test_uniform_superposition_explicit_num_qubits_s0_31():
    gate = UniformSuperpositionGate(3, num_qubits=3)
    assert gate.num_qubits == 3

def test_uniform_superposition_invalid_num_superpos_states_s0_32():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(1)
    with pytest.raises(ValueError):
        UniformSuperpositionGate(0)

def test_uniform_superposition_invalid_num_qubits_s0_33():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(4, num_qubits=1)

def test_uniform_superposition_produces_uniform_state_s0_34():
    """USup(4) should produce an equal superposition over 4 states."""
    gate = UniformSuperpositionGate(4)
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    sv = Statevector(qc)
    expected = Statevector([0.5, 0.5, 0.5, 0.5])
    assert sv.equiv(expected)

def test_uniform_superposition_non_power_of_two_state_s0_35():
    """USup(3) should produce a uniform superposition over 3 states."""
    gate = UniformSuperpositionGate(3)
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    sv = Statevector(qc)
    expected = Statevector([1 / math.sqrt(3), 1 / math.sqrt(3), 1 / math.sqrt(3), 0])
    assert sv.equiv(expected)

# === Segment 1 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Statevector
from qiskit.quantum_info.operators import Operator
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation, UniformSuperpositionGate

def test_state_preparation_num_qubits_with_non_int_raises_s1_1():
    """num_qubits may only be supplied when params is an integer."""
    with pytest.raises(QiskitError):
        StatePreparation([1, 0], num_qubits=1)

def test_state_preparation_num_qubits_with_statevector_raises_s1_2():
    sv = Statevector([1, 0])
    with pytest.raises(QiskitError):
        StatePreparation(sv, num_qubits=1)

def test_state_preparation_unnormalized_raises_s1_3():
    with pytest.raises(QiskitError):
        StatePreparation([1.0, 1.0])

def test_state_preparation_normalize_flag_s1_4():
    """normalize=True should accept unnormalized amplitudes."""
    sp = StatePreparation([1.0, 1.0], normalize=True)
    assert sp.num_qubits == 1
    sv = Statevector(sp.definition)
    assert math.isclose(np.linalg.norm(sv.data), 1.0, abs_tol=1e-10)

def test_state_preparation_non_power_of_two_length_raises_s1_5():
    with pytest.raises(QiskitError):
        StatePreparation([1, 0, 0])

def test_state_preparation_empty_vector_raises_s1_6():
    with pytest.raises(QiskitError):
        StatePreparation([])

def test_state_preparation_from_int_default_num_qubits_s1_7():
    sp = StatePreparation(5)
    assert sp.num_qubits == 3

def test_state_preparation_from_int_explicit_num_qubits_s1_8():
    sp = StatePreparation(1, num_qubits=4)
    assert sp.num_qubits == 4

def test_state_preparation_from_int_too_many_bits_raises_s1_9():
    sp = StatePreparation(8, num_qubits=2)
    with pytest.raises(QiskitError):
        sp.definition

def test_state_preparation_from_label_num_qubits_s1_10():
    sp = StatePreparation('01+')
    assert sp.num_qubits == 3

def test_state_preparation_from_label_inverse_s1_11():
    sp = StatePreparation('01', inverse=True)
    assert sp.name == 'state_preparation_dg'
    assert sp.label == 'State Preparation Dg'

def test_state_preparation_custom_label_inverse_s1_12():
    sp = StatePreparation('01', inverse=True, label='foo')
    assert sp.label == 'foo Dg'

def test_state_preparation_inverse_roundtrip_s1_13():
    sp = StatePreparation('01+')
    inv = sp.inverse()
    assert inv._inverse is True
    inv2 = inv.inverse()
    assert inv2._inverse is False

def test_state_preparation_inverse_from_int_preserves_num_qubits_s1_14():
    sp = StatePreparation(3, num_qubits=4)
    inv = sp.inverse()
    assert inv.num_qubits == 4

def test_state_preparation_inverse_default_label_reset_s1_15():
    sp = StatePreparation('01')
    inv = sp.inverse()
    assert inv.label == 'State Preparation Dg'

def test_state_preparation_broadcast_arguments_wrong_count_s1_16():
    sp = StatePreparation('01')
    qr = QuantumRegister(3, 'q')
    with pytest.raises(QiskitError):
        list(sp.broadcast_arguments([qr[:]], []))

def test_state_preparation_broadcast_arguments_ok_s1_17():
    sp = StatePreparation('01')
    qr = QuantumRegister(2, 'q')
    result = list(sp.broadcast_arguments([qr[:]], []))
    assert len(result) == 1
    flat_qargs, cargs = result[0]
    assert len(flat_qargs) == 2
    assert cargs == []

def test_state_preparation_validate_parameter_valid_labels_s1_18():
    sp = StatePreparation('01')
    for label in ['0', '1', '+', '-', 'l', 'r']:
        assert sp.validate_parameter(label) == label

def test_state_preparation_validate_parameter_invalid_label_s1_19():
    sp = StatePreparation('01')
    with pytest.raises(CircuitError):
        sp.validate_parameter('x')

def test_state_preparation_validate_parameter_numeric_s1_20():
    sp = StatePreparation('01')
    assert sp.validate_parameter(1) == complex(1)
    assert sp.validate_parameter(1.5) == complex(1.5)
    assert sp.validate_parameter(1 + 2j) == complex(1 + 2j)
    assert sp.validate_parameter(np.float64(2.0)) == complex(2.0)

def test_state_preparation_validate_parameter_invalid_type_s1_21():
    sp = StatePreparation('01')
    with pytest.raises(CircuitError):
        sp.validate_parameter([1, 2])

def test_state_preparation_return_repeat_s1_22():
    sp = StatePreparation('01')
    rep = sp._return_repeat(2)
    assert rep.name == 'state_preparation*2'
    assert rep.num_qubits == sp.num_qubits

def test_state_preparation_from_statevector_s1_23():
    sv = Statevector([1, 0])
    sp = StatePreparation(sv)
    assert sp.num_qubits == 1

def test_state_preparation_definition_from_label_matches_statevector_s1_24():
    sp = StatePreparation('+-')
    sv = Statevector(sp.definition)
    expected = Statevector([0.5, -0.5, 0.5, -0.5])
    assert sv.equiv(expected)

def test_state_preparation_definition_from_int_matches_statevector_s1_25():
    sp = StatePreparation(2, num_qubits=2)
    sv = Statevector(sp.definition)
    expected = Statevector([0, 0, 1, 0])
    assert sv.equiv(expected)

def test_state_preparation_definition_from_int_inverse_s1_26():
    sp = StatePreparation(2, num_qubits=2, inverse=True)
    sv = Statevector(sp.definition)
    expected = Statevector([0, 0, 1, 0])
    assert sv.equiv(expected)

def test_state_preparation_definition_synthesis_isometry_s1_27():
    sp = StatePreparation([1 / math.sqrt(2), 1 / math.sqrt(2)])
    sv = Statevector(sp.definition)
    expected = Statevector([1 / math.sqrt(2), 1 / math.sqrt(2)])
    assert sv.equiv(expected)

def test_state_preparation_definition_synthesis_isometry_inverse_s1_28():
    sp = StatePreparation([1 / math.sqrt(2), 1 / math.sqrt(2)], inverse=True)
    sv = Statevector(sp.definition)
    expected = Statevector([1 / math.sqrt(2), -1 / math.sqrt(2)])
    assert sv.equiv(expected)

def test_state_preparation_definition_from_label_inverse_s1_29():
    sp = StatePreparation('+', inverse=True)
    sv = Statevector(sp.definition)
    expected = Statevector([1 / math.sqrt(2), 1 / math.sqrt(2)])
    assert sv.equiv(expected)

def test_uniform_superposition_default_s1_30():
    gate = UniformSuperpositionGate()
    assert gate.num_qubits == 1
    assert gate.params == [2]

def test_uniform_superposition_invalid_num_superpos_states_s1_31():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(1)
    with pytest.raises(ValueError):
        UniformSuperpositionGate(0)
    with pytest.raises(ValueError):
        UniformSuperpositionGate(-3)

def test_uniform_superposition_num_qubits_too_small_s1_32():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(8, num_qubits=2)

def test_uniform_superposition_num_qubits_non_int_s1_33():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(4, num_qubits=2.5)

def test_uniform_superposition_power_of_two_definition_s1_34():
    gate = UniformSuperpositionGate(4)
    assert gate.num_qubits == 2
    sv = Statevector(gate.definition)
    expected = Statevector([0.5, 0.5, 0.5, 0.5])
    assert sv.equiv(expected)

def test_uniform_superposition_non_power_of_two_definition_s1_35():
    gate = UniformSuperpositionGate(3)
    assert gate.num_qubits == 2
    sv = Statevector(gate.definition)
    expected = Statevector([1 / math.sqrt(3), 1 / math.sqrt(3), 1 / math.sqrt(3), 0])
    assert sv.equiv(expected)

def test_uniform_superposition_even_non_power_of_two_s1_36():
    gate = UniformSuperpositionGate(6)
    assert gate.num_qubits == 3
    sv = Statevector(gate.definition)
    expected = Statevector([1 / math.sqrt(6)] * 6 + [0, 0])
    assert sv.equiv(expected)

def test_uniform_superposition_large_non_power_of_two_s1_37():
    gate = UniformSuperpositionGate(5)
    assert gate.num_qubits == 3
    sv = Statevector(gate.definition)
    expected = Statevector([1 / math.sqrt(5)] * 5 + [0, 0, 0])
    assert sv.equiv(expected)

def test_uniform_superposition_explicit_num_qubits_larger_s1_38():
    gate = UniformSuperpositionGate(3, num_qubits=3)
    assert gate.num_qubits == 3
    sv = Statevector(gate.definition)
    expected = Statevector([1 / math.sqrt(3), 1 / math.sqrt(3), 1 / math.sqrt(3)] + [0] * 5)
    assert sv.equiv(expected)

def test_uniform_superposition_operator_is_unitary_s1_39():
    gate = UniformSuperpositionGate(3)
    op = Operator(gate.definition)
    assert op.is_unitary()

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def test_state_preparation_from_int_definition_is_circuit_s2_1():
    """Constructing StatePreparation from an integer should build a valid
    QuantumCircuit definition with the expected number of qubits.
    """
    sp = StatePreparation(0, num_qubits=2)
    definition = sp.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == 2

def test_state_preparation_from_int_nonzero_definition_is_circuit_s2_2():
    """Non-zero integer state preparation should also produce a valid
    QuantumCircuit definition.
    """
    sp = StatePreparation(1, num_qubits=2)
    definition = sp.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == 2

def test_state_preparation_from_int_three_qubits_definition_is_circuit_s2_3():
    """Larger integer state preparation should produce a valid definition
    with the correct number of qubits.
    """
    sp = StatePreparation(3, num_qubits=3)
    definition = sp.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == 3

def test_state_preparation_from_int_definition_has_gates_s2_4():
    """The definition of an integer-based StatePreparation should contain
    at least one gate operation.
    """
    sp = StatePreparation(1, num_qubits=2)
    definition = sp.definition
    assert len(definition.data) >= 1

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.quantum_info import Statevector

def test_state_preparation_negative_amplitude_triggers_sgate_s3_1():
    """A state with a negative amplitude should append an SGate on the
    corresponding qubit, executing the uncovered line 138."""
    target = np.array([1.0, -1.0], dtype=complex) / np.sqrt(2.0)
    sp = StatePreparation(target, normalize=True)
    definition = sp.definition
    assert definition is not None
    gate_names = [inst.operation.name for inst in definition.data]
    assert 's' in gate_names
    sv = Statevector.from_instruction(definition)
    overlap = np.vdot(target, sv.data)
    assert np.isclose(abs(overlap), 1.0, atol=1e-08)

def test_state_preparation_negative_amplitude_multi_qubit_s3_2():
    """Multi-qubit state with a negative amplitude on a specific basis state
    should produce an S gate in the definition."""
    target = np.array([1.0, 1.0, -1.0, 1.0], dtype=complex) / 2.0
    sp = StatePreparation(target, normalize=True)
    definition = sp.definition
    assert definition is not None
    gate_names = [inst.operation.name for inst in definition.data]
    assert 's' in gate_names
    sv = Statevector.from_instruction(definition)
    overlap = np.vdot(target, sv.data)
    assert np.isclose(abs(overlap), 1.0, atol=1e-08)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def test_state_preparation_from_int_definition_is_circuit_s4_1():
    """Constructing from an integer should build a definition circuit."""
    sp = StatePreparation(1, num_qubits=2)
    definition = sp.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == 2

def test_state_preparation_from_int_definition_contains_x_gate_s4_2():
    """The definition for an integer state should contain X gates."""
    sp = StatePreparation(1, num_qubits=2)
    definition = sp.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert 'x' in op_names

def test_state_preparation_from_int_zero_has_no_x_gate_s4_3():
    """State |00> should not require any X gates."""
    sp = StatePreparation(0, num_qubits=2)
    definition = sp.definition
    op_names = [inst.operation.name for inst in definition.data]
    assert 'x' not in op_names

def test_state_preparation_from_int_all_ones_has_x_gates_s4_4():
    """State |11> should apply X gates to both qubits."""
    sp = StatePreparation(3, num_qubits=2)
    definition = sp.definition
    x_count = sum((1 for inst in definition.data if inst.operation.name == 'x'))
    assert x_count == 2

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.quantum_info import Statevector

def test_state_preparation_negative_amplitude_triggers_sdg_s5_1():
    """A state with a negative amplitude should exercise the SdgGate branch."""
    target = np.array([0.0, -1.0], dtype=complex)
    sp = StatePreparation(target)
    sv = Statevector(sp.definition)
    overlap = np.abs(np.vdot(target, sv.data))
    assert np.isclose(overlap, 1.0)

def test_state_preparation_negative_amplitude_multi_qubit_s5_2():
    """Multi-qubit state with negative amplitudes exercises SdgGate branch."""
    target = np.array([0.0, 0.0, 0.0, -1.0], dtype=complex)
    sp = StatePreparation(target)
    sv = Statevector(sp.definition)
    overlap = np.abs(np.vdot(target, sv.data))
    assert np.isclose(overlap, 1.0)

def test_state_preparation_negative_amplitude_definition_contains_sdg_s5_3():
    """The definition should contain an SdgGate when a negative amplitude is present."""
    from qiskit.circuit.library import SdgGate
    target = np.array([0.0, -1.0], dtype=complex)
    sp = StatePreparation(target)
    ops = sp.definition.data

    def contains_sdg(circuit):
        for inst in circuit.data:
            if isinstance(inst.operation, SdgGate):
                return True
            if getattr(inst.operation, 'definition', None) is not None:
                if contains_sdg(inst.operation.definition):
                    return True
        return False
    assert contains_sdg(sp.definition)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def test_state_preparation_arccos_branch_s6_1():
    """Execute the arccos branch in StatePreparation (line 332)."""
    state = np.array([-1.0, 0.0], dtype=complex)
    sp = StatePreparation(state)
    assert sp.num_qubits == 1
    definition = sp.definition
    assert definition is not None
    assert definition.num_qubits == 1

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.quantum_info import Statevector

def test_state_preparation_cry_ctrl_state_zero_line_335_s7_1():
    """Exercise the `qc.cry(..., ctrl_state="0")` branch in StatePreparation.

    This branch is taken when a controlled-RY with an open (zero) control is
    required while building the state-preparation circuit from a label.
    """
    sp = StatePreparation('01')
    definition = sp.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == 2
    sv = Statevector(definition)
    expected = Statevector.from_label('01')
    assert sv.equiv(expected)
    sp_dg = StatePreparation('01', inverse=True)
    definition_dg = sp_dg.definition
    assert isinstance(definition_dg, QuantumCircuit)
    assert definition_dg.num_qubits == 2

def test_state_preparation_cry_ctrl_state_zero_multiple_zeros_s7_2():
    """Exercise the ctrl_state="0" controlled-RY branch with several zeros."""
    for label in ('00', '001', '010', '100', '0000'):
        sp = StatePreparation(label)
        definition = sp.definition
        assert isinstance(definition, QuantumCircuit)
        assert definition.num_qubits == len(label)
        sv = Statevector(definition)
        expected = Statevector.from_label(label)
        assert sv.equiv(expected), f'failed for label {label!r}'

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.quantum_info import Statevector

def test_state_preparation_ch_zero_ctrl_state_branch_s8_1():
    """Exercise the ctrl_state='0' multi-controlled Hadamard branch (line 336).

    This branch is taken when the state preparation is built from a label
    containing a '+' or '-' symbol at a position where the preceding qubits
    are in the |0> state, forcing the use of a zero-controlled ch gate.
    """
    sp = StatePreparation('0+')
    definition = sp.definition
    assert isinstance(definition, QuantumCircuit)
    sv = Statevector.from_instruction(definition)
    expected = np.zeros(4, dtype=complex)
    expected[0] = 1 / np.sqrt(2)
    expected[1] = 1 / np.sqrt(2)
    assert np.allclose(sv.data, expected)

def test_state_preparation_ch_zero_ctrl_state_branch_longer_s8_2():
    """Longer label to ensure the zero-controlled ch branch is hit."""
    sp = StatePreparation('00+')
    definition = sp.definition
    assert isinstance(definition, QuantumCircuit)
    sv = Statevector.from_instruction(definition)
    expected = np.zeros(8, dtype=complex)
    expected[0] = 1 / np.sqrt(2)
    expected[1] = 1 / np.sqrt(2)
    assert np.allclose(sv.data, expected)

# === Segment 9 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def test_state_preparation_from_int_triggers_accumulation_line_s9_1():
    """Constructing from an integer whose binary expansion has multiple set bits
    should execute the accumulation line in the integer-to-label conversion."""
    sp = StatePreparation(5, num_qubits=3)
    assert sp.num_qubits == 3
    assert sp.params == [5 + 0j]
    sp2 = StatePreparation(7, num_qubits=3)
    assert sp2.params == [7 + 0j]
    sp3 = StatePreparation(6, num_qubits=3)
    assert sp3.params == [6 + 0j]
    definition = sp.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == 3
