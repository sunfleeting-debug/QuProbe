# === Segment 0 ===
import math
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.quantum_info.states.statevector import Statevector
from qiskit.exceptions import QiskitError

def test_stateprep_from_list_default_label_s0_1():
    params = [1.0, 0.0]
    gate = StatePreparation(params)
    assert gate._params_arg is params
    assert gate._inverse is False
    assert gate._name == 'state_preparation'
    assert gate._label == 'State Preparation'
    assert gate._from_label is False
    assert gate._from_int is False
    assert gate.num_qubits == 1
    assert gate.params == params

def test_stateprep_inverse_custom_label_s0_2():
    params = [1.0, 0.0]
    gate = StatePreparation(params, inverse=True, label='MyPrep')
    assert gate._inverse is True
    assert gate._name == 'state_preparation_dg'
    assert gate._label == 'MyPrep Dg'
    assert gate.num_qubits == 1

def test_stateprep_inverse_default_label_s0_3():
    params = [1.0, 0.0]
    gate = StatePreparation(params, inverse=True)
    assert gate._label == 'State Preparation Dg'
    assert gate._name == 'state_preparation_dg'

def test_stateprep_from_statevector_s0_4():
    sv = Statevector([1.0, 0.0])
    gate = StatePreparation(sv)
    assert gate._from_label is False
    assert gate._from_int is False
    assert gate.num_qubits == 1
    assert np.allclose(gate.params, [1.0, 0.0])

def test_stateprep_from_label_s0_5():
    gate = StatePreparation('01')
    assert gate._from_label is True
    assert gate._from_int is False
    assert gate.num_qubits == 2

def test_stateprep_from_int_s0_6():
    gate = StatePreparation(5, num_qubits=3)
    assert gate._from_label is False
    assert gate._from_int is True
    assert gate.num_qubits == 3
    assert gate.params == [5]

def test_stateprep_num_qubits_with_non_int_raises_s0_7():
    with pytest.raises(QiskitError):
        StatePreparation([1.0, 0.0], num_qubits=2)

def test_stateprep_normalize_s0_8():
    params = [2.0, 0.0]
    gate = StatePreparation(params, normalize=True)
    assert np.allclose(gate.params, [1.0, 0.0])
    assert gate.num_qubits == 1

def test_stateprep_unnormalized_raises_s0_9():
    with pytest.raises(QiskitError):
        StatePreparation([2.0, 0.0])

def test_stateprep_normalized_ok_s0_10():
    params = [1.0 / math.sqrt(2), 1.0 / math.sqrt(2)]
    gate = StatePreparation(params)
    assert gate.num_qubits == 1
    assert np.allclose(gate.params, params)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def test_validate_parameter_valid_strings_s1_1():
    """Cover line 232: valid string labels are returned unchanged."""
    gate = StatePreparation([1.0, 0.0])
    for label in ['0', '1', '+', '-', 'l', 'r']:
        assert gate.validate_parameter(label) == label

def test_validate_parameter_invalid_string_raises_s1_2():
    """Cover line 233: invalid string label raises CircuitError."""
    gate = StatePreparation([1.0, 0.0])
    with pytest.raises(CircuitError):
        gate.validate_parameter('invalid')

def test_validate_parameter_int_float_complex_s1_3():
    """Cover line 240: int/float/complex are converted to complex."""
    gate = StatePreparation([1.0, 0.0])
    assert gate.validate_parameter(1) == complex(1)
    assert gate.validate_parameter(1.5) == complex(1.5)
    assert gate.validate_parameter(1 + 2j) == complex(1 + 2j)

def test_validate_parameter_numpy_number_s1_4():
    """Cover lines 241-242: np.number is converted via .item() to complex."""
    gate = StatePreparation([1.0, 0.0])
    assert gate.validate_parameter(np.int64(3)) == complex(3)
    assert gate.validate_parameter(np.float64(2.5)) == complex(2.5)
    assert gate.validate_parameter(np.complex128(1 + 1j)) == complex(1 + 1j)

def test_validate_parameter_invalid_type_raises_s1_5():
    """Cover line 244: unsupported parameter type raises CircuitError."""
    gate = StatePreparation([1.0, 0.0])
    with pytest.raises(CircuitError):
        gate.validate_parameter([1, 2, 3])
    with pytest.raises(CircuitError):
        gate.validate_parameter(None)

# === Segment 2 ===
import math
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import UniformSuperpositionGate

def test_uniform_superposition_gate_num_superpos_states_too_small_s2_1():
    with pytest.raises(ValueError, match='num_superpos_states must be a positive integer greater than 1.'):
        UniformSuperpositionGate(num_superpos_states=1)
    with pytest.raises(ValueError, match='num_superpos_states must be a positive integer greater than 1.'):
        UniformSuperpositionGate(num_superpos_states=0)
    with pytest.raises(ValueError, match='num_superpos_states must be a positive integer greater than 1.'):
        UniformSuperpositionGate(num_superpos_states=-5)

def test_uniform_superposition_gate_num_qubits_none_s2_2():
    gate = UniformSuperpositionGate(num_superpos_states=5)
    assert gate.num_qubits == math.ceil(math.log2(5))
    assert gate.num_qubits == 3
    assert gate.params == [5]
    gate2 = UniformSuperpositionGate(num_superpos_states=2)
    assert gate2.num_qubits == 1
    assert gate2.params == [2]
    gate3 = UniformSuperpositionGate(num_superpos_states=8)
    assert gate3.num_qubits == 3
    assert gate3.params == [8]

def test_uniform_superposition_gate_num_qubits_invalid_s2_3():
    with pytest.raises(ValueError, match='num_qubits must be an integer greater than or equal to log2'):
        UniformSuperpositionGate(num_superpos_states=5, num_qubits=2)
    with pytest.raises(ValueError, match='num_qubits must be an integer greater than or equal to log2'):
        UniformSuperpositionGate(num_superpos_states=8, num_qubits=2)
    with pytest.raises(ValueError, match='num_qubits must be an integer greater than or equal to log2'):
        UniformSuperpositionGate(num_superpos_states=4, num_qubits=1.5)
    with pytest.raises(ValueError, match='num_qubits must be an integer greater than or equal to log2'):
        UniformSuperpositionGate(num_superpos_states=4, num_qubits='3')

def test_uniform_superposition_gate_num_qubits_valid_s2_4():
    gate = UniformSuperpositionGate(num_superpos_states=5, num_qubits=3)
    assert gate.num_qubits == 3
    assert gate.params == [5]
    gate2 = UniformSuperpositionGate(num_superpos_states=5, num_qubits=4)
    assert gate2.num_qubits == 4
    assert gate2.params == [5]
    gate3 = UniformSuperpositionGate(num_superpos_states=2, num_qubits=1)
    assert gate3.num_qubits == 1
    assert gate3.params == [2]
    gate4 = UniformSuperpositionGate(num_superpos_states=8, num_qubits=3)
    assert gate4.num_qubits == 3
    assert gate4.params == [8]

# === Segment 3 ===
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.circuit import QuantumRegister
from qiskit.exceptions import QiskitError

def test_broadcast_arguments_success_s3_1():
    """Cover lines 216, 224: flatten qargs and yield flat_qargs, []."""
    gate = StatePreparation([1, 0])
    qr = QuantumRegister(1, 'q')
    result = list(gate.broadcast_arguments([qr], []))
    assert result == [([qr[0]], [])]

def test_broadcast_arguments_multiple_qargs_s3_2():
    """Cover line 216 with multiple sublists and line 224."""
    gate = StatePreparation([1, 0, 0, 0])
    qr = QuantumRegister(2, 'q')
    result = list(gate.broadcast_arguments([qr], []))
    assert result == [([qr[0], qr[1]], [])]

def test_broadcast_arguments_wrong_num_qubits_s3_3():
    """Cover lines 218, 219: raise QiskitError when num_qubits mismatch."""
    gate = StatePreparation([1, 0])
    qr = QuantumRegister(2, 'q')
    with pytest.raises(QiskitError) as exc_info:
        list(gate.broadcast_arguments([qr], []))
    assert 'expects 1 qubits' in str(exc_info.value)
    assert '2 were provided' in str(exc_info.value)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def test_inverse_default_label_and_from_int_s4_1():
    sp = StatePreparation(5, num_qubits=3)
    inv = sp.inverse()
    assert isinstance(inv, StatePreparation)
    assert inv._inverse is True
    assert inv._from_int is True
    assert inv.num_qubits == sp.num_qubits
    assert inv.label == 'State Preparation Dg'
    assert inv._params_arg == 5

def test_inverse_custom_label_and_from_vector_s4_2():
    vec = np.array([1.0, 0.0], dtype=complex)
    sp = StatePreparation(vec, label='MyPrep')
    inv = sp.inverse()
    assert isinstance(inv, StatePreparation)
    assert inv._inverse is True
    assert inv._from_int is False
    assert inv.num_qubits == sp.num_qubits
    assert inv.label == 'MyPrep Dg'
    assert np.array_equal(inv._params_arg, vec)

def test_inverse_of_inverse_restores_original_s4_3():
    sp = StatePreparation(3, num_qubits=2)
    inv = sp.inverse()
    inv_inv = inv.inverse()
    assert inv_inv._inverse is False
    assert inv_inv._from_int is True
    assert inv_inv.num_qubits == sp.num_qubits
    assert inv_inv.label == 'State Preparation'
    assert inv_inv._params_arg == 3

def test_inverse_default_label_dg_branch_s4_4():
    sp = StatePreparation(1, num_qubits=1, inverse=True)
    assert sp.label == 'State Preparation Dg'
    inv = sp.inverse()
    assert inv.label == 'State Preparation'
    assert inv._inverse is False

# === Segment 5 ===
import math
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import UniformSuperpositionGate

def _op_names(definition):
    return [op.operation.name for op in definition.data]

def test_uniform_superposition_power_of_two_s5_1():
    """Cover lines 306, 308, 310-316 (power-of-two branch)."""
    gate = UniformSuperpositionGate(4)
    assert gate.num_qubits == 2
    assert gate.params == [4]
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 2
    assert definition.size() == 2
    ops = definition.data
    assert all((op.operation.name == 'h' for op in ops))
    assert {definition.find_bit(q).index for op in ops for q in op.qubits} == {0, 1}

def test_uniform_superposition_power_of_two_8_s5_2():
    """Cover power-of-two branch with m=3."""
    gate = UniformSuperpositionGate(8)
    assert gate.num_qubits == 3
    definition = gate.definition
    assert definition.num_qubits == 3
    assert definition.size() == 3
    assert all((op.operation.name == 'h' for op in definition.data))

def test_uniform_superposition_non_power_of_two_odd_s5_3():
    """Cover lines 318-329, 339 for an odd non-power-of-two M (M=3)."""
    gate = UniformSuperpositionGate(3)
    assert gate.num_qubits == 2
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 2
    names = _op_names(definition)
    assert 'x' in names
    assert 'ry' in names
    assert any((n.startswith('ch') for n in names))
    assert 'h' not in names
    ch_ops = [op for op in definition.data if op.operation.name.startswith('ch')]
    assert len(ch_ops) == 1
    assert ch_ops[0].operation.ctrl_state == 0

def test_uniform_superposition_non_power_of_two_even_s5_4():
    """Cover lines 318-329, 339 for an even non-power-of-two M (M=6)."""
    gate = UniformSuperpositionGate(6)
    assert gate.num_qubits == 3
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 3
    names = _op_names(definition)
    assert 'h' in names
    assert 'x' in names
    assert 'ry' in names
    assert any((n.startswith('ch') for n in names))
    h_ops = [op for op in definition.data if op.operation.name == 'h']
    assert len(h_ops) == 1
    assert definition.find_bit(h_ops[0].qubits[0]).index == 0

def test_uniform_superposition_loop_branch_s5_5():
    """Cover lines 331-337 (the for-loop over l_value)."""
    gate = UniformSuperpositionGate(7)
    assert gate.num_qubits == 3
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 3
    names = _op_names(definition)
    assert any((n.startswith('cry') for n in names))
    assert any((n.startswith('ch') for n in names))
    cry_ops = [op for op in definition.data if op.operation.name.startswith('cry')]
    assert len(cry_ops) == 1
    assert cry_ops[0].operation.ctrl_state == 0
    ch_ops = [op for op in definition.data if op.operation.name.startswith('ch')]
    assert len(ch_ops) == 2
    assert all((op.operation.ctrl_state == 0 for op in ch_ops))

def test_uniform_superposition_loop_branch_with_h_s5_6():
    """Cover lines 326-337 with l_value[0] > 0 and loop executed."""
    gate = UniformSuperpositionGate(14)
    assert gate.num_qubits == 4
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 4
    names = _op_names(definition)
    assert 'h' in names
    assert any((n.startswith('cry') for n in names))
    assert any((n.startswith('ch') for n in names))
    h_ops = [op for op in definition.data if op.operation.name == 'h']
    assert len(h_ops) == 1
    assert definition.find_bit(h_ops[0].qubits[0]).index == 0
    cry_ops = [op for op in definition.data if op.operation.name.startswith('cry')]
    assert len(cry_ops) == 1
    assert cry_ops[0].operation.ctrl_state == 0
    ch_ops = [op for op in definition.data if op.operation.name.startswith('ch')]
    assert len(ch_ops) == 2
    assert all((op.operation.ctrl_state == 0 for op in ch_ops))

def test_uniform_superposition_definition_is_set_s5_7():
    """Ensure self.definition is assigned (line 339) for non-power-of-two."""
    gate = UniformSuperpositionGate(5)
    assert gate.definition is not None
    assert gate.definition.num_qubits == 3

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.exceptions import QiskitError

def test_define_from_int_basic_s6_1():
    sp = StatePreparation(5, num_qubits=3)
    circ = sp.definition
    assert circ is not None
    assert circ.num_qubits == 3
    x_qubits = []
    for instruction in circ.data:
        if instruction.operation.name == 'x':
            x_qubits.append(circ.find_bit(instruction.qubits[0]).index)
    assert sorted(x_qubits) == [0, 2]

def test_define_from_int_zero_s6_2():
    sp = StatePreparation(0, num_qubits=4)
    circ = sp.definition
    assert circ.num_qubits == 4
    assert len(circ.data) == 0

def test_define_from_int_all_ones_s6_3():
    sp = StatePreparation(7, num_qubits=3)
    circ = sp.definition
    x_qubits = []
    for instruction in circ.data:
        if instruction.operation.name == 'x':
            x_qubits.append(circ.find_bit(instruction.qubits[0]).index)
    assert sorted(x_qubits) == [0, 1, 2]

def test_define_from_int_too_many_bits_raises_s6_4():
    sp = StatePreparation(8, num_qubits=3)
    with pytest.raises(QiskitError):
        _ = sp.definition

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def test_define_synthesis_isom_forward_s7_1():
    """Cover lines 173, 174, 176, 177, 184 (non-inverse path)."""
    params = np.array([1.0, 0.0], dtype=complex)
    gate = StatePreparation(params)
    circuit = gate._define_synthesis_isom()
    assert circuit.num_qubits == gate.num_qubits
    assert circuit.name == 'init_def'
    assert circuit.size() > 0
    assert circuit is not None
    assert circuit.num_qubits == 1

def test_define_synthesis_isom_inverse_s7_2():
    """Cover lines 181, 182 (inverse branch)."""
    params = np.array([1.0, 0.0], dtype=complex)
    gate = StatePreparation(params, inverse=True)
    circuit = gate._define_synthesis_isom()
    assert circuit is not None
    assert circuit.num_qubits == 1
    forward = StatePreparation(params)._define_synthesis_isom()
    assert circuit != forward

def test_define_synthesis_isom_multi_qubit_s7_3():
    """Cover the segment with a multi-qubit state to exercise isometry."""
    params = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    gate = StatePreparation(params)
    circuit = gate._define_synthesis_isom()
    assert circuit.num_qubits == 2
    assert circuit.name == 'init_def'
    assert circuit.size() > 0

def test_define_synthesis_isom_inverse_multi_qubit_s7_4():
    """Cover inverse branch with multi-qubit state."""
    params = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    gate = StatePreparation(params, inverse=True)
    circuit = gate._define_synthesis_isom()
    assert circuit.num_qubits == 2
    assert circuit is not None

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def test_define_from_label_branch_s8_1():
    """Cover line 118: _define dispatches to _define_from_label when params is a str."""
    gate = StatePreparation('01')
    assert gate._from_label is True
    assert gate._from_int is False
    definition = gate.definition
    assert definition is not None
    assert isinstance(definition, type(gate.definition))
    assert definition.size() > 0
    from qiskit.circuit.quantumcircuit import QuantumCircuit
    assert isinstance(definition, QuantumCircuit)

def test_define_from_int_branch_s8_2():
    """Cover line 120: _define dispatches to _define_from_int when params is an int."""
    gate = StatePreparation(5, num_qubits=3)
    assert gate._from_label is False
    assert gate._from_int is True
    definition = gate.definition
    assert definition is not None
    from qiskit.circuit.quantumcircuit import QuantumCircuit
    assert isinstance(definition, QuantumCircuit)
    assert definition.size() > 0

def test_define_synthesis_isom_branch_s8_3():
    """Cover line 122: _define dispatches to _define_synthesis_isom for vector params."""
    vec = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    gate = StatePreparation(vec)
    assert gate._from_label is False
    assert gate._from_int is False
    definition = gate.definition
    assert definition is not None
    from qiskit.circuit.quantumcircuit import QuantumCircuit
    assert isinstance(definition, QuantumCircuit)
    assert definition.size() > 0

def test_define_synthesis_isom_branch_single_qubit_s8_4():
    """Cover line 122 with a single-qubit state vector."""
    vec = np.array([1.0, 0.0], dtype=complex)
    gate = StatePreparation(vec)
    assert gate._from_label is False
    assert gate._from_int is False
    definition = gate.definition
    assert definition is not None
    from qiskit.circuit.quantumcircuit import QuantumCircuit
    assert isinstance(definition, QuantumCircuit)

# === Segment 9 ===
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.circuit.gate import Gate

def test_return_repeat_creates_gate_with_expected_name_and_qubits_s9_1():
    """Cover line 247: _return_repeat returns a Gate with name and num_qubits."""
    sp = StatePreparation([1.0, 0.0])
    result = sp._return_repeat(2.5)
    assert isinstance(result, Gate)
    assert result.name == f'{sp.name}*2.5'
    assert result.num_qubits == sp.num_qubits
    assert result.params == []

def test_return_repeat_inverse_name_and_qubits_s9_2():
    """Cover line 247 with an inverse StatePreparation to exercise name branch."""
    sp = StatePreparation([1.0, 0.0], inverse=True)
    result = sp._return_repeat(3)
    assert isinstance(result, Gate)
    assert result.name == f'{sp.name}*3'
    assert result.num_qubits == sp.num_qubits
    assert result.params == []

def test_return_repeat_with_integer_exponent_s9_3():
    """Cover line 247 with an integer exponent."""
    sp = StatePreparation([1.0, 0.0])
    result = sp._return_repeat(1)
    assert isinstance(result, Gate)
    assert result.name == f'{sp.name}*1'
    assert result.num_qubits == sp.num_qubits
    assert result.params == []

# === Segment 10 ===
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.circuit.library.standard_gates.x import XGate
from qiskit.circuit.library.standard_gates.h import HGate
from qiskit.circuit.library.standard_gates.s import SGate, SdgGate

def _ops(circuit):
    return [instruction.operation for instruction in circuit.data]

def test_define_from_label_plus_s10_1():
    """Covers line 132: '+' -> HGate."""
    gate = StatePreparation('+')
    circuit = gate.definition
    ops = _ops(circuit)
    assert len(ops) == 1
    assert isinstance(ops[0], HGate)

def test_define_from_label_minus_s10_2():
    """Covers lines 134-135: '-' -> XGate then HGate."""
    gate = StatePreparation('-')
    circuit = gate.definition
    ops = _ops(circuit)
    assert len(ops) == 2
    assert isinstance(ops[0], XGate)
    assert isinstance(ops[1], HGate)

def test_define_from_label_r_s10_3():
    """Covers lines 137-138: 'r' -> HGate then SGate."""
    gate = StatePreparation('r')
    circuit = gate.definition
    ops = _ops(circuit)
    assert len(ops) == 2
    assert isinstance(ops[0], HGate)
    assert isinstance(ops[1], SGate)

def test_define_from_label_l_s10_4():
    """Covers lines 140-141: 'l' -> HGate then SdgGate."""
    gate = StatePreparation('l')
    circuit = gate.definition
    ops = _ops(circuit)
    assert len(ops) == 2
    assert isinstance(ops[0], HGate)
    assert isinstance(ops[1], SdgGate)

def test_define_from_label_inverse_s10_5():
    """Covers line 144: inverse branch."""
    gate = StatePreparation('+', inverse=True)
    circuit = gate.definition
    ops = _ops(circuit)
    assert len(ops) == 1
    assert isinstance(ops[0], HGate)
    assert gate.name == 'state_preparation_dg'

def test_define_from_label_all_labels_s10_6():
    """Exercise all label branches together."""
    gate = StatePreparation('1+-rl')
    circuit = gate.definition
    ops = _ops(circuit)
    assert len(ops) == 8
    assert isinstance(ops[0], HGate)
    assert isinstance(ops[1], SdgGate)
    assert isinstance(ops[2], HGate)
    assert isinstance(ops[3], SGate)
    assert isinstance(ops[4], XGate)
    assert isinstance(ops[5], HGate)
    assert isinstance(ops[6], HGate)
    assert isinstance(ops[7], XGate)

# === Segment 11 ===
import math
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.exceptions import QiskitError

def test_get_num_qubits_from_int_without_num_qubits_s11_1():
    prep = StatePreparation(5)
    assert prep.num_qubits == int(math.log2(5)) + 1
    assert prep.num_qubits == 3

def test_get_num_qubits_from_int_with_num_qubits_s11_2():
    prep = StatePreparation(3, num_qubits=5)
    assert prep.num_qubits == 5

def test_get_num_qubits_from_string_s11_3():
    prep = StatePreparation('01')
    assert prep.num_qubits == 2

def test_get_num_qubits_from_vector_power_of_two_s11_4():
    params = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    prep = StatePreparation(params)
    assert prep.num_qubits == 2

def test_get_num_qubits_from_vector_not_power_of_two_s11_5():
    params = np.array([1.0, 0.0, 0.0], dtype=complex)
    with pytest.raises(QiskitError, match='Desired statevector length not a positive power of 2.'):
        StatePreparation(params)

def test_get_num_qubits_from_vector_length_one_s11_6():
    params = np.array([1.0], dtype=complex)
    with pytest.raises(QiskitError, match='Desired statevector length not a positive power of 2.'):
        StatePreparation(params)
