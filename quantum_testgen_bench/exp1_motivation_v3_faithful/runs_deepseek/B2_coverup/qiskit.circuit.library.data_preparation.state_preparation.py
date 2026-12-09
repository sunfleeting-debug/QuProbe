# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.statevector import Statevector

def test_state_preparation_from_statevector_s0_1():
    sv = Statevector.from_label('01')
    gate = StatePreparation(sv)
    assert gate.num_qubits == 2
    assert gate.label == 'State Preparation'
    assert gate.name == 'state_preparation'
    assert not gate._from_label
    assert not gate._from_int

def test_state_preparation_inverse_and_label_s0_2():
    sv = Statevector.from_label('0')
    gate = StatePreparation(sv, inverse=True, label='MyPrep')
    assert gate.name == 'state_preparation_dg'
    assert gate.label == 'MyPrep Dg'
    gate2 = StatePreparation(sv, inverse=True)
    assert gate2.label == 'State Preparation Dg'
    gate3 = StatePreparation(sv, label='Custom')
    assert gate3.label == 'Custom'

def test_state_preparation_from_label_s0_3():
    gate = StatePreparation('01')
    assert gate._from_label
    assert not gate._from_int
    assert gate.num_qubits == 2

def test_state_preparation_from_int_s0_4():
    gate = StatePreparation(5, num_qubits=3)
    assert gate._from_int
    assert not gate._from_label
    assert gate.num_qubits == 3

def test_state_preparation_num_qubits_with_non_int_raises_s0_5():
    with pytest.raises(QiskitError):
        StatePreparation([1, 0], num_qubits=2)

def test_state_preparation_normalize_s0_6():
    params = [1.0, 1.0]
    gate = StatePreparation(params, normalize=True)
    assert gate.num_qubits == 1
    expected = np.array([1.0, 1.0], dtype=np.complex128) / np.linalg.norm([1.0, 1.0])
    np.testing.assert_allclose(gate.params, expected)

def test_state_preparation_unnormalized_raises_s0_7():
    with pytest.raises(QiskitError):
        StatePreparation([1.0, 1.0])

def test_state_preparation_normalized_ok_s0_8():
    params = np.array([1.0, 0.0], dtype=np.complex128)
    gate = StatePreparation(params)
    assert gate.num_qubits == 1

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def test_validate_parameter_invalid_string_label_s1_1():
    """Line 233: an invalid string label raises CircuitError."""
    gate = StatePreparation('0')
    with pytest.raises(CircuitError) as exc_info:
        gate.validate_parameter('x')
    assert 'invalid param label' in str(exc_info.value)
    assert 'Label should be' in str(exc_info.value)

def test_validate_parameter_numpy_number_s1_2():
    """Lines 241-242: a numpy number is converted via .item()."""
    gate = StatePreparation('0')
    result = gate.validate_parameter(np.float64(0.5))
    assert result == complex(0.5)
    assert isinstance(result, complex)
    result_int = gate.validate_parameter(np.int32(3))
    assert result_int == complex(3)
    assert isinstance(result_int, complex)

def test_validate_parameter_invalid_type_s1_3():
    """Line 244: an unsupported type raises CircuitError."""
    gate = StatePreparation('0')
    with pytest.raises(CircuitError) as exc_info:
        gate.validate_parameter([1, 2, 3])
    assert 'invalid param type' in str(exc_info.value)

def test_validate_parameter_valid_string_labels_s1_4():
    """Sanity check: valid string labels are returned unchanged."""
    gate = StatePreparation('0')
    for label in ['0', '1', '+', '-', 'l', 'r']:
        assert gate.validate_parameter(label) == label

def test_validate_parameter_numeric_types_s1_5():
    """Sanity check: int/float/complex are converted to complex."""
    gate = StatePreparation('0')
    assert gate.validate_parameter(2) == complex(2)
    assert gate.validate_parameter(2.5) == complex(2.5)
    assert gate.validate_parameter(1 + 2j) == complex(1 + 2j)

# === Segment 2 ===
import math
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import UniformSuperpositionGate

def test_num_superpos_states_less_than_or_equal_to_one_raises_s2_1():
    """Line 294-295: num_superpos_states <= 1 must raise ValueError."""
    with pytest.raises(ValueError, match='num_superpos_states must be a positive integer greater than 1.'):
        UniformSuperpositionGate(num_superpos_states=1)
    with pytest.raises(ValueError, match='num_superpos_states must be a positive integer greater than 1.'):
        UniformSuperpositionGate(num_superpos_states=0)
    with pytest.raises(ValueError, match='num_superpos_states must be a positive integer greater than 1.'):
        UniformSuperpositionGate(num_superpos_states=-5)

def test_num_qubits_none_defaults_to_ceil_log2_s2_2():
    """Line 296-297: when num_qubits is None, it is set to ceil(log2(num_superpos_states))."""
    gate = UniformSuperpositionGate(num_superpos_states=5)
    assert gate.num_qubits == math.ceil(math.log2(5)) == 3
    assert gate.name == 'USup'
    assert gate.params == [5]
    gate2 = UniformSuperpositionGate(num_superpos_states=2)
    assert gate2.num_qubits == 1
    assert gate2.params == [2]
    gate3 = UniformSuperpositionGate(num_superpos_states=8)
    assert gate3.num_qubits == 3
    assert gate3.params == [8]

def test_num_qubits_valid_explicit_s2_3():
    """Line 298 (valid branch) and 302: explicit valid num_qubits is accepted."""
    gate = UniformSuperpositionGate(num_superpos_states=5, num_qubits=4)
    assert gate.num_qubits == 4
    assert gate.name == 'USup'
    assert gate.params == [5]
    gate2 = UniformSuperpositionGate(num_superpos_states=8, num_qubits=3)
    assert gate2.num_qubits == 3
    assert gate2.params == [8]

def test_num_qubits_too_small_raises_s2_4():
    """Line 298-301: num_qubits smaller than log2(num_superpos_states) raises ValueError."""
    with pytest.raises(ValueError, match='num_qubits must be an integer greater than or equal to log2\\(num_superpos_states\\).'):
        UniformSuperpositionGate(num_superpos_states=8, num_qubits=2)

def test_num_qubits_non_integer_raises_s2_5():
    """Line 298-301: non-integer num_qubits raises ValueError."""
    with pytest.raises(ValueError, match='num_qubits must be an integer greater than or equal to log2\\(num_superpos_states\\).'):
        UniformSuperpositionGate(num_superpos_states=4, num_qubits=2.0)
    with pytest.raises(ValueError, match='num_qubits must be an integer greater than or equal to log2\\(num_superpos_states\\).'):
        UniformSuperpositionGate(num_superpos_states=4, num_qubits='3')

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.exceptions import QiskitError

def test_broadcast_arguments_yields_flat_qargs_s3_1():
    """Cover line 224: broadcast_arguments yields the flattened qargs and empty cargs."""
    params = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    gate = StatePreparation(params)
    qr = QuantumRegister(2, 'q')
    qargs = [[qr[0], qr[1]]]
    cargs = []
    results = list(gate.broadcast_arguments(qargs, cargs))
    assert results == [([qr[0], qr[1]], [])]
    assert len(results) == 1
    flat_qargs, out_cargs = results[0]
    assert flat_qargs == [qr[0], qr[1]]
    assert out_cargs == []

def test_broadcast_arguments_raises_on_wrong_num_qubits_s3_2():
    """Cover lines 218-223: QiskitError raised when num_qubits mismatches flat_qargs."""
    params = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    gate = StatePreparation(params)
    assert gate.num_qubits == 2
    qr = QuantumRegister(3, 'q')
    qargs = [[qr[0], qr[1], qr[2]]]
    cargs = []
    with pytest.raises(QiskitError) as exc_info:
        list(gate.broadcast_arguments(qargs, cargs))
    msg = str(exc_info.value)
    assert 'StatePreparation parameter vector has 4 elements' in msg
    assert 'expects 2 qubits' in msg
    assert '3 were provided' in msg

def test_broadcast_arguments_via_circuit_append_s3_3():
    """Exercise broadcast_arguments through QuantumCircuit.append (success path)."""
    params = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    gate = StatePreparation(params)
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    assert qc.size() == 1
    assert qc.data[0].operation.name == 'state_preparation'
    assert [qc.find_bit(q).index for q in qc.data[0].qubits] == [0, 1]

def test_broadcast_arguments_via_circuit_append_raises_s3_4():
    """Exercise the error branch through QuantumCircuit.append."""
    params = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    gate = StatePreparation(params)
    qc = QuantumCircuit(3)
    with pytest.raises(QiskitError):
        qc.append(gate, [0, 1, 2])

# === Segment 4 ===
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def test_inverse_default_label_s4_1():
    """inverse() with default label should produce a StatePreparation Dg."""
    sp = StatePreparation([1, 0])
    inv = sp.inverse()
    assert isinstance(inv, StatePreparation)
    assert inv._inverse is True
    assert inv._label == 'State Preparation Dg'

def test_inverse_custom_label_s4_2():
    """inverse() with a custom label should append Dg to that label."""
    sp = StatePreparation([1, 0], label='My Prep')
    inv = sp.inverse()
    assert isinstance(inv, StatePreparation)
    assert inv._inverse is True
    assert inv._label == 'My Prep Dg'

def test_inverse_from_int_num_qubits_s4_3():
    """inverse() when constructed from int should keep num_qubits."""
    sp = StatePreparation(2)
    assert sp._from_int is True
    inv = sp.inverse()
    assert isinstance(inv, StatePreparation)
    assert inv._inverse is True
    assert inv.num_qubits == 2

def test_inverse_not_from_int_num_qubits_s4_4():
    """inverse() when not from int should carry over num_qubits."""
    sp = StatePreparation([1, 0])
    assert sp._from_int is False
    inv = sp.inverse()
    assert inv.num_qubits == 1

def test_inverse_double_inverse_label_s4_5():
    """inverse() of an inverse should reset the default label."""
    sp = StatePreparation([1, 0])
    inv = sp.inverse()
    assert inv._label == 'State Preparation Dg'
    inv2 = inv.inverse()
    assert inv2._inverse is False
    assert inv2._label == 'State Preparation'

# === Segment 5 ===
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.circuit.library.standard_gates.x import XGate
from qiskit.circuit.library.standard_gates.h import HGate
from qiskit.circuit.library.standard_gates.s import SGate, SdgGate

def _gate_names(circuit):
    return [instruction.operation.name for instruction in circuit.data]

def _isinstance_types(ops, expected_types):
    """Compare operations against expected gate classes using isinstance.

    Qiskit uses singleton subclasses (e.g. _SingletonHGate) so exact type
    comparison fails; isinstance is the correct check.
    """
    if len(ops) != len(expected_types):
        return False
    return all((isinstance(op, exp) for op, exp in zip(ops, expected_types)))

def test_define_from_label_all_branches_s5_1():
    """Exercise every branch of _define_from_label: '1', '+', '-', 'r', 'l'."""
    gate = StatePreparation('1+-rl')
    assert gate.num_qubits == 5
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 5
    names = _gate_names(definition)
    assert names == ['h', 'sdg', 'h', 's', 'x', 'h', 'h', 'x']
    ops_by_qubit = {}
    for instruction in definition.data:
        qubit_index = definition.find_bit(instruction.qubits[0]).index
        ops_by_qubit.setdefault(qubit_index, []).append(instruction.operation)
    assert _isinstance_types(ops_by_qubit[0], [HGate, SdgGate])
    assert _isinstance_types(ops_by_qubit[1], [HGate, SGate])
    assert _isinstance_types(ops_by_qubit[2], [XGate, HGate])
    assert _isinstance_types(ops_by_qubit[3], [HGate])
    assert _isinstance_types(ops_by_qubit[4], [XGate])

def test_define_from_label_inverse_branch_s5_2():
    """Exercise the self._inverse branch (lines 143-144)."""
    gate = StatePreparation('1+-rl', inverse=True)
    assert gate.num_qubits == 5
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 5
    forward = StatePreparation('1+-rl').definition
    expected_inverse = forward.inverse()
    assert _gate_names(definition) == _gate_names(expected_inverse)
    assert _gate_names(definition.inverse()) == _gate_names(forward)

def test_define_from_label_single_qubit_branches_s5_3():
    """Each single-character label should produce the expected single-qubit ops."""
    expectations = {'1': [XGate], '+': [HGate], '-': [XGate, HGate], 'r': [HGate, SGate], 'l': [HGate, SdgGate]}
    for label, expected_types in expectations.items():
        gate = StatePreparation(label)
        assert gate.num_qubits == 1
        definition = gate.definition
        assert definition is not None
        actual_ops = [inst.operation for inst in definition.data]
        assert _isinstance_types(actual_ops, expected_types), f'label={label!r}'

def test_define_from_label_inverse_single_qubit_s5_4():
    """Inverse branch with a single-qubit label."""
    gate = StatePreparation('l', inverse=True)
    definition = gate.definition
    assert definition is not None
    actual_ops = [inst.operation for inst in definition.data]
    assert _isinstance_types(actual_ops, [SGate, HGate])

# === Segment 6 ===
import math
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import UniformSuperpositionGate

def test_uniform_superposition_gate_power_of_two_s6_1():
    """Power-of-2 branch: lines 310-316."""
    gate = UniformSuperpositionGate(4)
    qc = gate.definition
    assert qc is not None
    assert qc.num_qubits == 2
    assert qc.count_ops().get('h', 0) == 2

def test_uniform_superposition_gate_odd_with_loop_s6_2():
    """Odd num_superpos_states with >=3 set bits: covers 306-339, l_value[0]==0 branch and loop."""
    num = 11
    gate = UniformSuperpositionGate(num)
    qc = gate.definition
    assert qc is not None
    assert qc.num_qubits == math.ceil(math.log2(num))
    ops = qc.count_ops()
    assert ops.get('h', 0) == 0
    assert ops.get('ry', 0) == 1
    assert ops.get('cry_o0', 0) == 1
    assert ops.get('ch_o0', 0) == 3
    assert ops.get('x', 0) == 2

def test_uniform_superposition_gate_even_with_loop_s6_3():
    """Even num_superpos_states with >=3 set bits: covers l_value[0]>0 branch and loop."""
    num = 14
    gate = UniformSuperpositionGate(num)
    qc = gate.definition
    assert qc is not None
    assert qc.num_qubits == math.ceil(math.log2(num))
    ops = qc.count_ops()
    assert ops.get('h', 0) == 1
    assert ops.get('ry', 0) == 1
    assert ops.get('cry_o0', 0) == 1
    assert ops.get('ch_o0', 0) == 2
    assert ops.get('x', 0) == 2

def test_uniform_superposition_gate_no_loop_s6_4():
    """Non-power-of-2 with exactly 2 set bits: loop body (331-337) not entered."""
    num = 6
    gate = UniformSuperpositionGate(num)
    qc = gate.definition
    assert qc is not None
    ops = qc.count_ops()
    assert ops.get('cry_o0', 0) == 0
    assert ops.get('ry', 0) == 1
    assert ops.get('ch_o0', 0) == 1
    assert ops.get('h', 0) == 1

def test_uniform_superposition_gate_definition_qubits_match_s6_5():
    """Definition qubit count matches the gate's num_qubits (no state pollution)."""
    gate = UniformSuperpositionGate(11)
    qc = gate.definition
    assert qc.num_qubits == gate.num_qubits
    assert gate.definition.num_qubits == gate.num_qubits

# === Segment 7 ===
import math
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.exceptions import QiskitError

def test_get_num_qubits_raises_for_non_power_of_two_s7_1():
    """Line 198: a list whose length is not a positive power of 2 must raise."""
    with pytest.raises(QiskitError, match='positive power of 2'):
        StatePreparation([1 / math.sqrt(3), 1 / math.sqrt(3), 1 / math.sqrt(3)])

def test_get_num_qubits_raises_for_non_power_of_two_normalized_s7_2():
    """Line 198: normalized non-power-of-two length must still raise."""
    with pytest.raises(QiskitError, match='positive power of 2'):
        StatePreparation([1 / math.sqrt(3), 1 / math.sqrt(3), 1 / math.sqrt(3)], normalize=True)

def test_get_num_qubits_accepts_power_of_two_s7_3():
    """Sanity check: a valid power-of-two length does not raise."""
    gate = StatePreparation([1 / math.sqrt(2), 1 / math.sqrt(2)])
    assert gate.num_qubits == 1

# === Segment 8 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.circuit.library.standard_gates.x import XGate
from qiskit.exceptions import QiskitError

def test_define_from_int_normal_path_s8_1():
    """Cover lines 149-169: normal int-based definition with 1 bits set."""
    gate = StatePreparation(5, num_qubits=3)
    assert gate._from_int is True
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == 3
    x_qubits = set()
    for instruction in definition.data:
        if isinstance(instruction.operation, XGate):
            x_qubits.add(definition.find_bit(instruction.qubits[0]).index)
    assert x_qubits == {0, 2}
    from qiskit.quantum_info import Statevector
    sv = Statevector(definition)
    expected = Statevector.from_label('101')
    assert sv.equiv(expected)

def test_define_from_int_all_zeros_s8_2():
    """Cover the loop where no bit is '1' (branch not taken)."""
    gate = StatePreparation(0, num_qubits=3)
    definition = gate.definition
    assert definition.num_qubits == 3
    assert all((not isinstance(inst.operation, XGate) for inst in definition.data))

def test_define_from_int_raises_when_too_many_bits_s8_3():
    """Cover lines 157-161: raise QiskitError when intstr exceeds num_qubits."""
    gate = StatePreparation(-5, num_qubits=3)
    assert gate._from_int is True
    with pytest.raises(QiskitError) as exc_info:
        _ = gate.definition
    msg = str(exc_info.value)
    assert 'StatePreparation integer has' in msg
    assert 'exceeds the' in msg
    assert 'number of qubits in the circuit, 3' in msg

# === Segment 9 ===
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.quantum_info import Statevector

def test_define_synthesis_isom_from_list_s9_1():
    """Line 122: params is a list -> _define_synthesis_isom branch executes."""
    params = [1.0, 0.0]
    gate = StatePreparation(params)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 1
    sv = Statevector.from_instruction(definition)
    assert np.allclose(sv.data, np.array([1.0, 0.0]))

def test_define_synthesis_isom_from_array_s9_2():
    """Line 122: params is a numpy array -> _define_synthesis_isom branch executes."""
    params = np.array([0.0, 1.0], dtype=complex)
    gate = StatePreparation(params)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 1
    sv = Statevector.from_instruction(definition)
    assert np.allclose(sv.data, np.array([0.0, 1.0]))

def test_define_synthesis_isom_from_statevector_s9_3():
    """Line 122: params is a Statevector -> _define_synthesis_isom branch executes."""
    params = Statevector([1.0, 0.0])
    gate = StatePreparation(params)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 1
    sv = Statevector.from_instruction(definition)
    assert np.allclose(sv.data, np.array([1.0, 0.0]))

def test_define_synthesis_isom_inverse_s9_4():
    """Line 122 with inverse=True exercises the inverse return path."""
    params = [1.0, 0.0]
    gate = StatePreparation(params, inverse=True)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 1
    sv = Statevector.from_instruction(definition)
    assert np.allclose(sv.data, np.array([1.0, 0.0]))

def test_define_synthesis_isom_two_qubits_s9_5():
    """Line 122 with a 2-qubit amplitude vector."""
    params = [0.5, 0.5, 0.5, 0.5]
    gate = StatePreparation(params)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 2
    sv = Statevector.from_instruction(definition)
    assert np.allclose(sv.data, np.array(params))

# === Segment 10 ===
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.circuit.gate import Gate

def test_return_repeat_via_repeat_method_s10_1():
    """Exercise StatePreparation._return_repeat (line 247) through Instruction.repeat."""
    params = np.array([1.0, 0.0], dtype=complex)
    gate = StatePreparation(params)
    repeated = gate.repeat(3)
    assert isinstance(repeated, Gate)
    assert repeated.name == f'{gate.name}*3'
    assert repeated.num_qubits == gate.num_qubits
    assert repeated.params == []

def test_return_repeat_direct_call_s10_2():
    """Directly call _return_repeat to guarantee line 247 executes."""
    params = np.array([1.0, 0.0], dtype=complex)
    gate = StatePreparation(params)
    result = gate._return_repeat(2.5)
    assert isinstance(result, Gate)
    assert result.name == f'{gate.name}*2.5'
    assert result.num_qubits == gate.num_qubits
    assert result.params == []

def test_return_repeat_inverse_gate_s10_3():
    """Ensure _return_repeat works for the inverse variant too."""
    params = np.array([1.0, 0.0], dtype=complex)
    gate = StatePreparation(params, inverse=True)
    result = gate._return_repeat(4)
    assert isinstance(result, Gate)
    assert result.name == f'{gate.name}*4'
    assert result.num_qubits == gate.num_qubits
    assert result.params == []

# === Segment 11 ===
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.circuit.library.standard_gates.h import HGate
from qiskit.circuit.library.standard_gates.s import SdgGate

def test_define_from_label_l_branch_continues_loop_s11_1():
    """Branch 139->128: an 'l' param processed mid-loop continues iterating.

    Using label 'l0', reversed iteration yields '0' then 'l'. When 'l' is
    processed (line 139) the loop must continue back to line 128.
    """
    gate = StatePreparation('l0')
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 2
    ops = definition.data
    op_names = [instruction.operation.name for instruction in ops]
    assert 'h' in op_names
    assert 'sdg' in op_names
    l_ops = [instruction.operation for instruction in ops if definition.find_bit(instruction.qubits[0]).index == 1]
    assert len(l_ops) == 2
    assert isinstance(l_ops[0], HGate)
    assert isinstance(l_ops[1], SdgGate)

def test_define_from_label_l_branch_continues_loop_inverse_s11_2():
    """Same branch 139->128 but with inverse=True to exercise the inverse path."""
    gate = StatePreparation('l0', inverse=True)
    definition = gate.definition
    assert definition is not None
    assert definition.num_qubits == 2
    op_names = [instruction.operation.name for instruction in definition.data]
    assert 's' in op_names
    assert 'h' in op_names
