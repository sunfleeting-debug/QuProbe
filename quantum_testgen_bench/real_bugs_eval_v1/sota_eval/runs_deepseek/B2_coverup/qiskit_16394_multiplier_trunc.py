# === Segment 0 ===
import warnings
import pytest
from qiskit.circuit.library.arithmetic.multipliers.multiplier import Multiplier

def test_multiplier_default_num_result_qubits_s0_1():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mult = Multiplier(num_state_qubits=3)
    assert mult.num_state_qubits == 3
    assert mult.num_result_qubits == 6
    assert mult.name == 'Multiplier'

def test_multiplier_explicit_num_result_qubits_s0_2():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mult = Multiplier(num_state_qubits=3, num_result_qubits=4, name='MyMult')
    assert mult.num_state_qubits == 3
    assert mult.num_result_qubits == 4
    assert mult.name == 'MyMult'

def test_multiplier_num_result_qubits_boundaries_s0_3():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mult_low = Multiplier(num_state_qubits=3, num_result_qubits=3)
        mult_high = Multiplier(num_state_qubits=3, num_result_qubits=6)
    assert mult_low.num_result_qubits == 3
    assert mult_high.num_result_qubits == 6

def test_multiplier_invalid_num_state_qubits_s0_4():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='at least 1'):
            Multiplier(num_state_qubits=0)
        with pytest.raises(ValueError, match='at least 1'):
            Multiplier(num_state_qubits=-1)

def test_multiplier_num_result_qubits_too_small_s0_5():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='smaller than number of input state qubits'):
            Multiplier(num_state_qubits=3, num_result_qubits=2)

def test_multiplier_num_result_qubits_too_large_s0_6():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(ValueError, match='larger than twice the number of input state qubits'):
            Multiplier(num_state_qubits=3, num_result_qubits=7)

# === Segment 1 ===
import pytest
from qiskit.circuit.library.arithmetic.multipliers.multiplier import MultiplierGate

def test_multiplier_gate_default_result_qubits_s1_1():
    gate = MultiplierGate(num_state_qubits=3)
    assert gate.num_state_qubits == 3
    assert gate.num_result_qubits == 6
    assert gate.num_qubits == 2 * 3 + 6
    assert gate.name == 'Multiplier'
    assert gate.label is None

def test_multiplier_gate_explicit_result_qubits_and_label_s1_2():
    gate = MultiplierGate(num_state_qubits=2, num_result_qubits=3, label='my_mult')
    assert gate.num_state_qubits == 2
    assert gate.num_result_qubits == 3
    assert gate.num_qubits == 2 * 2 + 3
    assert gate.label == 'my_mult'

def test_multiplier_gate_result_qubits_boundaries_s1_3():
    gate_low = MultiplierGate(num_state_qubits=4, num_result_qubits=4)
    assert gate_low.num_result_qubits == 4
    assert gate_low.num_qubits == 2 * 4 + 4
    gate_high = MultiplierGate(num_state_qubits=4, num_result_qubits=8)
    assert gate_high.num_result_qubits == 8
    assert gate_high.num_qubits == 2 * 4 + 8

def test_multiplier_gate_invalid_num_state_qubits_s1_4():
    with pytest.raises(ValueError, match='at least 1'):
        MultiplierGate(num_state_qubits=0)
    with pytest.raises(ValueError, match='at least 1'):
        MultiplierGate(num_state_qubits=-1)

def test_multiplier_gate_invalid_num_result_qubits_too_small_s1_5():
    with pytest.raises(ValueError, match='num_result_qubits'):
        MultiplierGate(num_state_qubits=3, num_result_qubits=2)

def test_multiplier_gate_invalid_num_result_qubits_too_large_s1_6():
    with pytest.raises(ValueError, match='num_result_qubits'):
        MultiplierGate(num_state_qubits=3, num_result_qubits=7)

# === Segment 2 ===
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library.arithmetic.multipliers.multiplier import MultiplierGate

def test_multiplier_gate_define_populates_definition_s2_1():
    """Calling _define should populate the definition via multiplier_qft_r17."""
    gate = MultiplierGate(num_state_qubits=2, num_result_qubits=4)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == gate.num_qubits
    assert gate.num_qubits == 2 * 2 + 4

def test_multiplier_gate_define_default_result_qubits_s2_2():
    """_define should work when num_result_qubits defaults to 2 * num_state_qubits."""
    gate = MultiplierGate(num_state_qubits=3)
    assert gate.num_result_qubits == 6
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == gate.num_qubits
    assert gate.num_qubits == 2 * 3 + 6

def test_multiplier_gate_define_minimal_state_qubits_s2_3():
    """_define should work for the minimal num_state_qubits = 1."""
    gate = MultiplierGate(num_state_qubits=1, num_result_qubits=2)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == gate.num_qubits
    assert gate.num_qubits == 2 * 1 + 2

def test_multiplier_gate_define_restricted_result_qubits_s2_4():
    """_define should work when num_result_qubits is between n and 2n."""
    gate = MultiplierGate(num_state_qubits=3, num_result_qubits=4)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == gate.num_qubits
    assert gate.num_qubits == 2 * 3 + 4

def test_multiplier_gate_define_via_definition_property_s2_5():
    """Accessing the definition property should trigger _define."""
    gate = MultiplierGate(num_state_qubits=2, num_result_qubits=3)
    definition = gate.definition
    assert definition is not None
    assert isinstance(definition, QuantumCircuit)
    assert definition.num_qubits == gate.num_qubits
