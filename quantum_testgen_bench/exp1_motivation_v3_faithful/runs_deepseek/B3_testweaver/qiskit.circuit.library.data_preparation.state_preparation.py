# === Segment 0 ===
import math
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import UniformSuperpositionGate
from qiskit.circuit.quantumcircuit import QuantumCircuit
from qiskit.quantum_info import Statevector

def test_default_construction_s0_1():
    gate = UniformSuperpositionGate()
    assert gate.name == 'USup'
    assert gate.num_qubits == 1
    assert gate.params == [2]

def test_num_qubits_inferred_from_num_superpos_states_s0_2():
    gate = UniformSuperpositionGate(num_superpos_states=5)
    assert gate.num_qubits == math.ceil(math.log2(5))
    assert gate.params == [5]

def test_explicit_num_qubits_s0_3():
    gate = UniformSuperpositionGate(num_superpos_states=5, num_qubits=4)
    assert gate.num_qubits == 4
    assert gate.params == [5]

def test_invalid_num_superpos_states_s0_4():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(num_superpos_states=1)
    with pytest.raises(ValueError):
        UniformSuperpositionGate(num_superpos_states=0)
    with pytest.raises(ValueError):
        UniformSuperpositionGate(num_superpos_states=-3)

def test_invalid_num_qubits_s0_5():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(num_superpos_states=5, num_qubits=2)
    with pytest.raises(ValueError):
        UniformSuperpositionGate(num_superpos_states=5, num_qubits=1.5)

def test_definition_power_of_two_s0_6():
    gate = UniformSuperpositionGate(num_superpos_states=4)
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == 2
    assert definition.count_ops().get('h', 0) == 2

def test_definition_non_power_of_two_s0_7():
    gate = UniformSuperpositionGate(num_superpos_states=5)
    definition = gate.definition
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == 3

def test_uniform_superposition_state_power_of_two_s0_8():
    n = 3
    m = 2 ** n
    gate = UniformSuperpositionGate(num_superpos_states=m)
    qc = QuantumCircuit(n)
    qc.append(gate, range(n))
    sv = Statevector(qc)
    expected = np.ones(m) / np.sqrt(m)
    assert np.allclose(sv.data, expected)

def test_uniform_superposition_state_non_power_of_two_s0_9():
    m = 5
    n = math.ceil(math.log2(m))
    gate = UniformSuperpositionGate(num_superpos_states=m)
    qc = QuantumCircuit(n)
    qc.append(gate, range(n))
    sv = Statevector(qc)
    expected = np.zeros(2 ** n, dtype=complex)
    expected[:m] = 1 / np.sqrt(m)
    assert np.allclose(sv.data, expected)

def test_uniform_superposition_state_even_non_power_of_two_s0_10():
    m = 6
    n = math.ceil(math.log2(m))
    gate = UniformSuperpositionGate(num_superpos_states=m)
    qc = QuantumCircuit(n)
    qc.append(gate, range(n))
    sv = Statevector(qc)
    expected = np.zeros(2 ** n, dtype=complex)
    expected[:m] = 1 / np.sqrt(m)
    assert np.allclose(sv.data, expected)

def test_uniform_superposition_state_with_extra_qubits_s0_11():
    m = 3
    n = 4
    gate = UniformSuperpositionGate(num_superpos_states=m, num_qubits=n)
    qc = QuantumCircuit(n)
    qc.append(gate, range(n))
    sv = Statevector(qc)
    expected = np.zeros(2 ** n, dtype=complex)
    expected[:m] = 1 / np.sqrt(m)
    assert np.allclose(sv.data, expected)

def test_uniform_superposition_state_large_m_s0_12():
    m = 11
    n = math.ceil(math.log2(m))
    gate = UniformSuperpositionGate(num_superpos_states=m)
    qc = QuantumCircuit(n)
    qc.append(gate, range(n))
    sv = Statevector(qc)
    expected = np.zeros(2 ** n, dtype=complex)
    expected[:m] = 1 / np.sqrt(m)
    assert np.allclose(sv.data, expected)

# === Segment 1 ===
import math
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.statevector import Statevector

def test_init_from_statevector_s1_1():
    sv = Statevector([1, 0])
    gate = StatePreparation(sv)
    assert gate.num_qubits == 1
    assert gate.name == 'state_preparation'
    assert gate.label == 'State Preparation'
    assert gate._from_label is False
    assert gate._from_int is False

def test_init_from_list_normalized_s1_2():
    gate = StatePreparation([1, 0])
    assert gate.num_qubits == 1
    assert gate._from_label is False
    assert gate._from_int is False

def test_init_from_list_unnormalized_raises_s1_3():
    with pytest.raises(QiskitError):
        StatePreparation([1, 1])

def test_init_from_list_normalize_true_s1_4():
    gate = StatePreparation([1, 1], normalize=True)
    assert gate.num_qubits == 1

def test_init_from_string_label_s1_5():
    gate = StatePreparation('01')
    assert gate._from_label is True
    assert gate._from_int is False
    assert gate.num_qubits == 2

def test_init_from_int_s1_6():
    gate = StatePreparation(5, num_qubits=3)
    assert gate._from_int is True
    assert gate._from_label is False
    assert gate.num_qubits == 3

def test_init_from_int_without_num_qubits_s1_7():
    gate = StatePreparation(5)
    assert gate._from_int is True
    assert gate.num_qubits == 3

def test_init_num_qubits_with_non_int_raises_s1_8():
    with pytest.raises(QiskitError):
        StatePreparation([1, 0], num_qubits=2)
    with pytest.raises(QiskitError):
        StatePreparation('0', num_qubits=2)

def test_init_inverse_s1_9():
    gate = StatePreparation([1, 0], inverse=True)
    assert gate.name == 'state_preparation_dg'
    assert gate.label == 'State Preparation Dg'

def test_init_inverse_with_label_s1_10():
    gate = StatePreparation([1, 0], inverse=True, label='MyPrep')
    assert gate.name == 'state_preparation_dg'
    assert gate.label == 'MyPrep Dg'

def test_init_custom_label_s1_11():
    gate = StatePreparation([1, 0], label='MyPrep')
    assert gate.label == 'MyPrep'
    assert gate.name == 'state_preparation'

def test_init_params_arg_stored_s1_12():
    params = [1, 0]
    gate = StatePreparation(params)
    assert gate._params_arg is params

def test_init_inverse_flag_stored_s1_13():
    gate = StatePreparation([1, 0], inverse=True)
    assert gate._inverse is True
    gate2 = StatePreparation([1, 0])
    assert gate2._inverse is False

def test_init_normalize_with_statevector_s1_14():
    sv = Statevector([1, 0])
    gate = StatePreparation(sv, normalize=True)
    assert gate.num_qubits == 1

def test_init_normalize_with_unnormalized_list_s1_15():
    gate = StatePreparation([2, 0], normalize=True)
    assert gate.num_qubits == 1

def test_init_unnormalized_list_raises_without_normalize_s1_16():
    with pytest.raises(QiskitError):
        StatePreparation([2, 0])

def test_init_int_zero_s1_17():
    gate = StatePreparation(0, num_qubits=2)
    assert gate._from_int is True
    assert gate.num_qubits == 2

def test_init_string_label_single_s1_18():
    gate = StatePreparation('0')
    assert gate._from_label is True
    assert gate.num_qubits == 1

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def _make_sp():
    return StatePreparation([1, 0])

def test_validate_parameter_valid_strings_s2_1():
    sp = _make_sp()
    for label in ['0', '1', '+', '-', 'l', 'r']:
        assert sp.validate_parameter(label) == label

def test_validate_parameter_invalid_string_raises_s2_2():
    sp = _make_sp()
    for bad in ['2', 'x', '', 'L', 'R', '00', '01']:
        with pytest.raises(CircuitError):
            sp.validate_parameter(bad)

def test_validate_parameter_int_float_complex_s2_3():
    sp = _make_sp()
    assert sp.validate_parameter(0) == complex(0)
    assert sp.validate_parameter(1) == complex(1)
    assert sp.validate_parameter(-3) == complex(-3)
    assert sp.validate_parameter(2.5) == complex(2.5)
    assert sp.validate_parameter(-0.0) == complex(-0.0)
    assert sp.validate_parameter(1 + 2j) == complex(1 + 2j)
    assert sp.validate_parameter(3j) == complex(3j)

def test_validate_parameter_numpy_numbers_s2_4():
    sp = _make_sp()
    assert sp.validate_parameter(np.int32(5)) == complex(5)
    assert sp.validate_parameter(np.int64(-7)) == complex(-7)
    assert sp.validate_parameter(np.float32(1.5)) == complex(1.5)
    assert sp.validate_parameter(np.float64(-2.25)) == complex(-2.25)
    assert sp.validate_parameter(np.complex64(1 + 1j)) == complex(1 + 1j)
    assert sp.validate_parameter(np.complex128(-1 - 2j)) == complex(-1 - 2j)

def test_validate_parameter_invalid_types_raise_s2_5():
    sp = _make_sp()
    for bad in [None, [1], (1,), {'a': 1}, object(), b'0']:
        with pytest.raises(CircuitError):
            sp.validate_parameter(bad)

def test_validate_parameter_bool_is_int_subclass_s2_6():
    sp = _make_sp()
    assert sp.validate_parameter(True) == complex(1)
    assert sp.validate_parameter(False) == complex(0)

# === Segment 3 ===
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.exceptions import QiskitError

def test_broadcast_arguments_correct_number_of_qubits_s3_1():
    """Test that broadcast_arguments yields the correct flat qargs when the number of qubits matches."""
    params = [0.5, 0.5, 0.5, 0.5]
    sp = StatePreparation(params)
    qargs = [[0], [1]]
    cargs = []
    result = list(sp.broadcast_arguments(qargs, cargs))
    assert len(result) == 1
    flat_qargs, flat_cargs = result[0]
    assert flat_qargs == [0, 1]
    assert flat_cargs == []

def test_broadcast_arguments_incorrect_number_of_qubits_s3_2():
    """Test that broadcast_arguments raises QiskitError when the number of qubits does not match."""
    params = [0.5, 0.5, 0.5, 0.5]
    sp = StatePreparation(params)
    qargs = [[0]]
    cargs = []
    with pytest.raises(QiskitError) as exc_info:
        list(sp.broadcast_arguments(qargs, cargs))
    error_msg = str(exc_info.value)
    assert '2' in error_msg
    assert '1' in error_msg

def test_broadcast_arguments_multiple_qubits_in_sublist_s3_3():
    """Test that broadcast_arguments flattens nested qargs correctly."""
    params = [1.0] + [0.0] * 7
    sp = StatePreparation(params)
    qargs = [[0, 1, 2]]
    cargs = []
    result = list(sp.broadcast_arguments(qargs, cargs))
    assert len(result) == 1
    flat_qargs, flat_cargs = result[0]
    assert flat_qargs == [0, 1, 2]
    assert flat_cargs == []

def test_broadcast_arguments_empty_qargs_s3_4():
    """Test that broadcast_arguments raises QiskitError when no qubits are provided."""
    params = [0.5, 0.5, 0.5, 0.5]
    sp = StatePreparation(params)
    qargs = []
    cargs = []
    with pytest.raises(QiskitError) as exc_info:
        list(sp.broadcast_arguments(qargs, cargs))
    error_msg = str(exc_info.value)
    assert '2' in error_msg
    assert '0' in error_msg

def test_broadcast_arguments_extra_qubits_s3_5():
    """Test that broadcast_arguments raises QiskitError when too many qubits are provided."""
    params = [0.5, 0.5, 0.5, 0.5]
    sp = StatePreparation(params)
    qargs = [[0], [1], [2]]
    cargs = []
    with pytest.raises(QiskitError) as exc_info:
        list(sp.broadcast_arguments(qargs, cargs))
    error_msg = str(exc_info.value)
    assert '2' in error_msg
    assert '3' in error_msg

def test_broadcast_arguments_cargs_ignored_s3_6():
    """Test that cargs are ignored and an empty list is yielded."""
    params = [0.5, 0.5, 0.5, 0.5]
    sp = StatePreparation(params)
    qargs = [[0], [1]]
    cargs = [[0], [1]]
    result = list(sp.broadcast_arguments(qargs, cargs))
    assert len(result) == 1
    flat_qargs, flat_cargs = result[0]
    assert flat_qargs == [0, 1]
    assert flat_cargs == []

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.circuit.library.standard_gates.x import XGate
from qiskit.circuit.library.standard_gates.h import HGate
from qiskit.circuit.library.standard_gates.s import SGate, SdgGate

def _make_state_prep(label, inverse=False):
    """Helper to build a StatePreparation from a label string."""
    sp = StatePreparation(label)
    if inverse:
        sp = sp.inverse()
    return sp

def _gate_names(circuit):
    return [inst.operation.name for inst in circuit.data]

def _qubit_indices(circuit):
    """Return the index of the qubit each instruction acts on.

    Qubit objects in Qiskit do not expose an ``index`` attribute directly;
    the index is obtained via the circuit's ``find_bit`` method.
    """
    indices = []
    for inst in circuit.data:
        qubit = inst.qubits[0]
        indices.append(circuit.find_bit(qubit).index)
    return indices

def test_define_from_label_single_qubit_states_s4_1():
    sp = _make_state_prep('0')
    circ = sp.definition
    assert circ.num_qubits == 1
    assert _gate_names(circ) == []
    sp = _make_state_prep('1')
    circ = sp.definition
    assert _gate_names(circ) == ['x']
    sp = _make_state_prep('+')
    circ = sp.definition
    assert _gate_names(circ) == ['h']
    sp = _make_state_prep('-')
    circ = sp.definition
    assert _gate_names(circ) == ['x', 'h']
    sp = _make_state_prep('r')
    circ = sp.definition
    assert _gate_names(circ) == ['h', 's']
    sp = _make_state_prep('l')
    circ = sp.definition
    assert _gate_names(circ) == ['h', 'sdg']

def test_define_from_label_multi_qubit_ordering_s4_2():
    sp = _make_state_prep('10')
    circ = sp.definition
    assert circ.num_qubits == 2
    assert _gate_names(circ) == ['x']
    assert _qubit_indices(circ) == [1]
    sp = _make_state_prep('01')
    circ = sp.definition
    assert _gate_names(circ) == ['x']
    assert _qubit_indices(circ) == [0]

def test_define_from_label_multi_qubit_mixed_s4_3():
    sp = _make_state_prep('+-r')
    circ = sp.definition
    assert circ.num_qubits == 3
    names = _gate_names(circ)
    assert names == ['h', 's', 'x', 'h', 'h']
    assert _qubit_indices(circ) == [0, 0, 1, 1, 2]

def test_define_from_label_inverse_s4_4():
    sp = _make_state_prep('1', inverse=True)
    circ = sp.definition
    assert _gate_names(circ) == ['x']
    sp = _make_state_prep('r', inverse=True)
    circ = sp.definition
    assert _gate_names(circ) == ['sdg', 'h']
    sp = _make_state_prep('l', inverse=True)
    circ = sp.definition
    assert _gate_names(circ) == ['s', 'h']

def test_define_from_label_inverse_multi_qubit_s4_5():
    sp = _make_state_prep('+-r', inverse=True)
    circ = sp.definition
    assert circ.num_qubits == 3
    assert _gate_names(circ) == ['h', 'h', 'x', 'sdg', 'h']
    assert _qubit_indices(circ) == [2, 1, 1, 0, 0]

# === Segment 5 ===
import math
import pytest
from qiskit.exceptions import QiskitError
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def _make_instance():
    return StatePreparation([1, 0])

def test_get_num_qubits_from_string_s5_1():
    sp = _make_instance()
    assert sp._get_num_qubits(None, '01') == 2
    assert sp._get_num_qubits(None, '0101') == 4
    assert sp._get_num_qubits(99, 'abc') == 3

def test_get_num_qubits_from_int_with_none_s5_2():
    sp = _make_instance()
    assert sp._get_num_qubits(None, 1) == 1
    assert sp._get_num_qubits(None, 2) == 2
    assert sp._get_num_qubits(None, 3) == 2
    assert sp._get_num_qubits(None, 4) == 3
    assert sp._get_num_qubits(None, 8) == 4
    assert sp._get_num_qubits(None, 9) == 4

def test_get_num_qubits_from_int_with_explicit_num_qubits_s5_3():
    sp = _make_instance()
    assert sp._get_num_qubits(5, 4) == 5
    assert sp._get_num_qubits(0, 8) == 0

def test_get_num_qubits_from_sequence_s5_4():
    sp = _make_instance()
    assert sp._get_num_qubits(None, [1, 0]) == 1
    assert sp._get_num_qubits(None, [1, 0, 0, 0]) == 2
    assert sp._get_num_qubits(None, [0] * 8) == 3
    assert sp._get_num_qubits(None, [0] * 16) == 4

def test_get_num_qubits_from_sequence_ignores_num_qubits_s5_5():
    sp = _make_instance()
    assert sp._get_num_qubits(7, [1, 0]) == 1

def test_get_num_qubits_invalid_length_raises_s5_6():
    sp = _make_instance()
    with pytest.raises(QiskitError):
        sp._get_num_qubits(None, [1, 0, 0])
    with pytest.raises(QiskitError):
        sp._get_num_qubits(None, [1, 0, 0, 0, 0])
    with pytest.raises(QiskitError):
        sp._get_num_qubits(None, [1, 0, 0, 0, 0, 0, 0])

def test_get_num_qubits_empty_sequence_raises_s5_7():
    sp = _make_instance()
    with pytest.raises((QiskitError, ValueError)):
        sp._get_num_qubits(None, [])

def test_get_num_qubits_power_of_two_boundaries_s5_8():
    sp = _make_instance()
    with pytest.raises(QiskitError):
        sp._get_num_qubits(None, [1])
    assert sp._get_num_qubits(None, [1, 0]) == 1
    assert sp._get_num_qubits(None, [0] * 1024) == 10

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
from qiskit.quantum_info import Statevector

def test_define_synthesis_isom_basic_s6_1():
    """Test that _define_synthesis_isom returns a circuit implementing the state."""
    params = [1, 0]
    sp = StatePreparation(params)
    circuit = sp._define_synthesis_isom()
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits == 1
    sv = Statevector.from_instruction(circuit)
    expected = Statevector([1, 0])
    assert sv.equiv(expected)

def test_define_synthesis_isom_superposition_s6_2():
    """Test a superposition state preparation."""
    params = [1 / np.sqrt(2), 1 / np.sqrt(2)]
    sp = StatePreparation(params)
    circuit = sp._define_synthesis_isom()
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits == 1
    sv = Statevector.from_instruction(circuit)
    expected = Statevector(params)
    assert sv.equiv(expected)

def test_define_synthesis_isom_two_qubits_s6_3():
    """Test a two-qubit state preparation."""
    params = [0.5, 0.5, 0.5, 0.5]
    sp = StatePreparation(params)
    circuit = sp._define_synthesis_isom()
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits == 2
    sv = Statevector.from_instruction(circuit)
    expected = Statevector(params)
    assert sv.equiv(expected)

def test_define_synthesis_isom_inverse_s6_4():
    """Test that the inverse flag produces the inverse circuit."""
    params = [1 / np.sqrt(2), 1 / np.sqrt(2)]
    sp = StatePreparation(params)
    sp._inverse = True
    circuit = sp._define_synthesis_isom()
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits == 1
    forward = StatePreparation(params)._define_synthesis_isom()
    combined = forward.compose(circuit)
    sv = Statevector.from_instruction(combined)
    expected = Statevector([1, 0])
    assert sv.equiv(expected)

def test_define_synthesis_isom_register_name_s6_5():
    """Test that the returned circuit uses the expected register name."""
    params = [1, 0]
    sp = StatePreparation(params)
    circuit = sp._define_synthesis_isom()
    assert len(circuit.qregs) == 1
    assert circuit.qregs[0].name == 'q'
    assert circuit.qregs[0].size == 1

def test_define_synthesis_isom_three_qubits_s6_6():
    """Test a three-qubit state preparation."""
    params = np.zeros(8)
    params[0] = 1.0
    sp = StatePreparation(params)
    circuit = sp._define_synthesis_isom()
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits == 3
    sv = Statevector.from_instruction(circuit)
    expected = Statevector(params)
    assert sv.equiv(expected)

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def test_define_from_label_s7_1():
    """Test that _define uses _define_from_label when _from_label is True."""
    sp = StatePreparation('01')
    assert sp._from_label is True
    assert sp._from_int is False
    sp._define()
    assert sp.definition is not None
    assert sp.definition == sp._define_from_label()

def test_define_from_int_s7_2():
    """Test that _define uses _define_from_int when _from_int is True."""
    sp = StatePreparation(2, 2)
    assert sp._from_int is True
    assert sp._from_label is False
    sp._define()
    assert sp.definition is not None
    assert sp.definition == sp._define_from_int()

def test_define_synthesis_isom_s7_3():
    """Test that _define uses _define_synthesis_isom for a generic state vector."""
    state = np.array([1, 0, 0, 0], dtype=complex)
    sp = StatePreparation(state)
    assert sp._from_label is False
    assert sp._from_int is False
    sp._define()
    assert sp.definition is not None
    assert sp.definition == sp._define_synthesis_isom()

def test_define_from_label_sets_definition_s7_4():
    """Test that _define sets a non-None definition for label-based preparation."""
    sp = StatePreparation('1')
    sp._define()
    assert sp.definition is not None
    assert len(sp.definition.qubits) == 1

def test_define_from_int_sets_definition_s7_5():
    """Test that _define sets a non-None definition for int-based preparation."""
    sp = StatePreparation(1, 2)
    sp._define()
    assert sp.definition is not None
    assert len(sp.definition.qubits) == 2

def test_define_synthesis_isom_sets_definition_s7_6():
    """Test that _define sets a non-None definition for isometry-based preparation."""
    state = np.array([0, 1], dtype=complex)
    sp = StatePreparation(state)
    sp._define()
    assert sp.definition is not None
    assert len(sp.definition.qubits) == 1

# === Segment 8 ===
import pytest
from qiskit.circuit.gate import Gate
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def test_return_repeat_returns_gate_with_expected_name_and_qubits_s8_1():
    sp = StatePreparation([1, 0])
    result = sp._return_repeat(2)
    assert isinstance(result, Gate)
    assert result.name == f'{sp.name}*2'
    assert result.num_qubits == sp.num_qubits
    assert result.params == []

def test_return_repeat_with_float_exponent_s8_2():
    sp = StatePreparation([1, 0])
    result = sp._return_repeat(1.5)
    assert isinstance(result, Gate)
    assert result.name == f'{sp.name}*1.5'
    assert result.num_qubits == sp.num_qubits
    assert result.params == []

def test_return_repeat_with_zero_exponent_s8_3():
    sp = StatePreparation([1, 0])
    result = sp._return_repeat(0)
    assert isinstance(result, Gate)
    assert result.name == f'{sp.name}*0'
    assert result.num_qubits == sp.num_qubits
    assert result.params == []

def test_return_repeat_with_negative_exponent_s8_4():
    sp = StatePreparation([1, 0])
    result = sp._return_repeat(-3)
    assert isinstance(result, Gate)
    assert result.name == f'{sp.name}*-3'
    assert result.num_qubits == sp.num_qubits
    assert result.params == []

def test_return_repeat_preserves_num_qubits_for_multiqubit_state_s8_5():
    sp = StatePreparation([1, 0, 0, 0])
    result = sp._return_repeat(4)
    assert isinstance(result, Gate)
    assert result.name == f'{sp.name}*4'
    assert result.num_qubits == 2
    assert result.params == []

def test_return_repeat_does_not_mutate_original_s8_6():
    sp = StatePreparation([1, 0])
    original_name = sp.name
    original_num_qubits = sp.num_qubits
    original_params = list(sp.params)
    _ = sp._return_repeat(7)
    assert sp.name == original_name
    assert sp.num_qubits == original_num_qubits
    assert list(sp.params) == original_params

# === Segment 9 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation

def test_define_from_int_raises_qiskit_error_when_int_exceeds_num_qubits_s9_1():
    """Test that _define_from_int raises QiskitError when the integer
    representation requires more bits than num_qubits.

    This exercises the TARGET LINE (line 158) in
    StatePreparation._define_from_int.
    """
    with pytest.raises(QiskitError) as exc_info:
        StatePreparation(7, num_qubits=2).definition
    error_msg = str(exc_info.value)
    assert 'StatePreparation integer has 3 bits' in error_msg
    assert 'exceeds the number of qubits in the circuit, 2' in error_msg

def test_define_from_int_raises_for_larger_int_s9_2():
    """Additional coverage: a larger integer with a small num_qubits also
    triggers the same QiskitError at the TARGET LINE."""
    with pytest.raises(QiskitError) as exc_info:
        StatePreparation(255, num_qubits=3).definition
    error_msg = str(exc_info.value)
    assert 'StatePreparation integer has 8 bits' in error_msg
    assert 'exceeds the number of qubits in the circuit, 3' in error_msg
