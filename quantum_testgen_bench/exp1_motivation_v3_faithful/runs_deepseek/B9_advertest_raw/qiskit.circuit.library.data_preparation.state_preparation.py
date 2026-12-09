# === Segment 0 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation, UniformSuperpositionGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Statevector

def test_state_preparation_init_from_label_s0_1():
    gate = StatePreparation('01')
    assert gate.num_qubits == 2
    assert gate.name == 'state_preparation'
    assert gate.label == 'State Preparation'

def test_state_preparation_init_from_label_inverse_s0_2():
    gate = StatePreparation('01', inverse=True)
    assert gate.name == 'state_preparation_dg'
    assert gate.label == 'State Preparation Dg'

def test_state_preparation_init_from_label_custom_label_s0_3():
    gate = StatePreparation('01', label='foo')
    assert gate.label == 'foo'

def test_state_preparation_init_from_label_custom_label_inverse_s0_4():
    gate = StatePreparation('01', label='foo', inverse=True)
    assert gate.label == 'foo Dg'

def test_state_preparation_init_from_int_s0_5():
    gate = StatePreparation(3, num_qubits=2)
    assert gate.num_qubits == 2

def test_state_preparation_init_from_int_no_num_qubits_s0_6():
    gate = StatePreparation(3)
    assert gate.num_qubits == 2

def test_state_preparation_init_from_int_num_qubits_too_small_s0_7():
    gate = StatePreparation(5, num_qubits=2)
    with pytest.raises(QiskitError):
        gate.definition

def test_state_preparation_init_num_qubits_with_non_int_raises_s0_8():
    with pytest.raises(QiskitError):
        StatePreparation([1, 0], num_qubits=1)

def test_state_preparation_init_num_qubits_with_str_raises_s0_9():
    with pytest.raises(QiskitError):
        StatePreparation('01', num_qubits=2)

def test_state_preparation_init_from_statevector_s0_10():
    sv = Statevector([1, 0])
    gate = StatePreparation(sv)
    assert gate.num_qubits == 1

def test_state_preparation_init_normalize_s0_11():
    gate = StatePreparation([1, 1], normalize=True)
    assert gate.num_qubits == 1

def test_state_preparation_init_unnormalized_raises_s0_12():
    with pytest.raises(QiskitError):
        StatePreparation([1, 1])

def test_state_preparation_init_non_power_of_two_raises_s0_13():
    with pytest.raises(QiskitError):
        StatePreparation([1, 0, 0])

def test_state_preparation_init_empty_params_raises_s0_14():
    with pytest.raises(QiskitError):
        StatePreparation([])

def test_state_preparation_define_from_label_zero_s0_15():
    gate = StatePreparation('0')
    assert gate.definition.num_qubits == 1

def test_state_preparation_define_from_label_one_s0_16():
    gate = StatePreparation('1')
    assert gate.definition.num_qubits == 1

def test_state_preparation_define_from_label_plus_s0_17():
    gate = StatePreparation('+')
    assert gate.definition.num_qubits == 1

def test_state_preparation_define_from_label_minus_s0_18():
    gate = StatePreparation('-')
    assert gate.definition.num_qubits == 1

def test_state_preparation_define_from_label_r_s0_19():
    gate = StatePreparation('r')
    assert gate.definition.num_qubits == 1

def test_state_preparation_define_from_label_l_s0_20():
    gate = StatePreparation('l')
    assert gate.definition.num_qubits == 1

def test_state_preparation_define_from_label_multi_s0_21():
    gate = StatePreparation('01+-rl')
    assert gate.definition.num_qubits == 6

def test_state_preparation_define_from_label_inverse_s0_22():
    gate = StatePreparation('01', inverse=True)
    assert gate.definition.num_qubits == 2

def test_state_preparation_define_from_int_zero_s0_23():
    gate = StatePreparation(0, num_qubits=1)
    assert gate.definition.num_qubits == 1

def test_state_preparation_define_from_int_one_s0_24():
    gate = StatePreparation(1, num_qubits=1)
    assert gate.definition.num_qubits == 1

def test_state_preparation_define_from_int_multi_s0_25():
    gate = StatePreparation(5, num_qubits=3)
    assert gate.definition.num_qubits == 3

def test_state_preparation_define_from_int_too_large_raises_s0_26():
    gate = StatePreparation(8, num_qubits=3)
    with pytest.raises(QiskitError):
        gate.definition

def test_state_preparation_define_synthesis_isom_s0_27():
    gate = StatePreparation([1, 0])
    assert gate.definition.num_qubits == 1

def test_state_preparation_define_synthesis_isom_two_qubits_s0_28():
    gate = StatePreparation([1, 0, 0, 0])
    assert gate.definition.num_qubits == 2

def test_state_preparation_define_synthesis_isom_inverse_s0_29():
    gate = StatePreparation([1, 0], inverse=True)
    assert gate.definition.num_qubits == 1

def test_state_preparation_get_num_qubits_str_s0_30():
    gate = StatePreparation('0101')
    assert gate.num_qubits == 4

def test_state_preparation_get_num_qubits_int_s0_31():
    gate = StatePreparation(7)
    assert gate.num_qubits == 3

def test_state_preparation_get_num_qubits_int_with_num_qubits_s0_32():
    gate = StatePreparation(7, num_qubits=4)
    assert gate.num_qubits == 4

def test_state_preparation_get_num_qubits_list_s0_33():
    gate = StatePreparation([1, 0, 0, 0])
    assert gate.num_qubits == 2

def test_state_preparation_get_num_qubits_non_power_of_two_s0_34():
    with pytest.raises(QiskitError):
        StatePreparation([1, 0, 0])

def test_state_preparation_inverse_from_label_s0_35():
    gate = StatePreparation('01')
    inv = gate.inverse()
    assert inv.name == 'state_preparation_dg'
    assert inv.label == 'State Preparation Dg'

def test_state_preparation_inverse_twice_s0_36():
    gate = StatePreparation('01')
    inv = gate.inverse().inverse()
    assert inv.name == 'state_preparation'

def test_state_preparation_inverse_from_int_s0_37():
    gate = StatePreparation(3, num_qubits=2)
    inv = gate.inverse()
    assert inv.num_qubits == 2

def test_state_preparation_inverse_custom_label_s0_38():
    gate = StatePreparation('01', label='foo')
    inv = gate.inverse()
    assert inv.label == 'foo Dg'

def test_state_preparation_inverse_custom_label_twice_s0_39():
    gate = StatePreparation('01', label='foo')
    inv = gate.inverse().inverse()
    assert inv.label == 'foo Dg'

def test_state_preparation_broadcast_arguments_ok_s0_40():
    gate = StatePreparation('01')
    q = QuantumRegister(2, 'q')
    qargs = [[q[0], q[1]]]
    result = list(gate.broadcast_arguments(qargs, []))
    assert len(result) == 1
    assert result[0][0] == [q[0], q[1]]
    assert result[0][1] == []

def test_state_preparation_broadcast_arguments_wrong_count_s0_41():
    gate = StatePreparation('01')
    q = QuantumRegister(3, 'q')
    qargs = [[q[0], q[1], q[2]]]
    with pytest.raises(QiskitError):
        list(gate.broadcast_arguments(qargs, []))

def test_state_preparation_validate_parameter_str_valid_s0_42():
    gate = StatePreparation('0')
    for p in ['0', '1', '+', '-', 'l', 'r']:
        assert gate.validate_parameter(p) == p

def test_state_preparation_validate_parameter_str_invalid_s0_43():
    gate = StatePreparation('0')
    with pytest.raises(CircuitError):
        gate.validate_parameter('x')

def test_state_preparation_validate_parameter_int_s0_44():
    gate = StatePreparation('0')
    assert gate.validate_parameter(1) == complex(1)

def test_state_preparation_validate_parameter_float_s0_45():
    gate = StatePreparation('0')
    assert gate.validate_parameter(0.5) == complex(0.5)

def test_state_preparation_validate_parameter_complex_s0_46():
    gate = StatePreparation('0')
    assert gate.validate_parameter(1 + 2j) == complex(1 + 2j)

def test_state_preparation_validate_parameter_numpy_number_s0_47():
    gate = StatePreparation('0')
    assert gate.validate_parameter(np.float64(0.5)) == complex(0.5)

def test_state_preparation_validate_parameter_invalid_type_s0_48():
    gate = StatePreparation('0')
    with pytest.raises(CircuitError):
        gate.validate_parameter([1, 2])

def test_state_preparation_return_repeat_s0_49():
    gate = StatePreparation('01')
    repeated = gate._return_repeat(2)
    assert repeated.name == 'state_preparation*2'
    assert repeated.num_qubits == 2

def test_uniform_superposition_gate_default_s0_50():
    gate = UniformSuperpositionGate()
    assert gate.num_qubits == 1
    assert gate.params == [2]

def test_uniform_superposition_gate_num_qubits_none_s0_51():
    gate = UniformSuperpositionGate(5)
    assert gate.num_qubits == 3

def test_uniform_superposition_gate_num_qubits_given_s0_52():
    gate = UniformSuperpositionGate(5, num_qubits=4)
    assert gate.num_qubits == 4

def test_uniform_superposition_gate_num_superpos_states_one_raises_s0_53():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(1)

def test_uniform_superposition_gate_num_superpos_states_zero_raises_s0_54():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(0)

def test_uniform_superposition_gate_num_superpos_states_negative_raises_s0_55():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(-1)

def test_uniform_superposition_gate_num_qubits_too_small_raises_s0_56():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(5, num_qubits=2)

def test_uniform_superposition_gate_num_qubits_non_int_raises_s0_57():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(5, num_qubits=3.0)

def test_uniform_superposition_gate_define_power_of_two_s0_58():
    gate = UniformSuperpositionGate(4)
    assert gate.definition.num_qubits == 2

def test_uniform_superposition_gate_define_power_of_two_two_s0_59():
    gate = UniformSuperpositionGate(8)
    assert gate.definition.num_qubits == 3

def test_uniform_superposition_gate_define_non_power_of_two_s0_60():
    gate = UniformSuperpositionGate(3)
    assert gate.definition.num_qubits == 2

def test_uniform_superposition_gate_define_non_power_of_two_five_s0_61():
    gate = UniformSuperpositionGate(5)
    assert gate.definition.num_qubits == 3

def test_uniform_superposition_gate_define_non_power_of_two_six_s0_62():
    gate = UniformSuperpositionGate(6)
    assert gate.definition.num_qubits == 3

def test_uniform_superposition_gate_define_non_power_of_two_seven_s0_63():
    gate = UniformSuperpositionGate(7)
    assert gate.definition.num_qubits == 3

def test_uniform_superposition_gate_define_even_s0_64():
    gate = UniformSuperpositionGate(6)
    assert gate.definition.num_qubits == 3

def test_uniform_superposition_gate_define_odd_s0_65():
    gate = UniformSuperpositionGate(5)
    assert gate.definition.num_qubits == 3

def test_uniform_superposition_gate_define_large_s0_66():
    gate = UniformSuperpositionGate(11)
    assert gate.definition.num_qubits == 4

# === Segment 1 ===
def test_state_preparation_from_label_reversed_order_s1_1():
    """The label string is applied to qubits in reversed order.

    For the label '10', the original code reverses the params so that
    qubit 0 gets '0' and qubit 1 gets '1', producing the state |10>.
    The mutant iterates in the original order, producing |01> instead.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    gate = StatePreparation('10')
    state = Statevector(gate.definition)
    assert state.probabilities_dict() == {'10': 1.0}

# === Segment 2 ===
def test_state_preparation_from_label_one_bit_s2_1():
    """A label containing '1' must apply an X gate on the corresponding qubit.

    For the label '1', the original code applies an XGate (since param == "1"),
    producing the state |1>. The mutant checks param == "0" instead, so no X
    gate is applied and the state remains |0>.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    gate = StatePreparation('1')
    state = Statevector(gate.definition)
    assert state.probabilities_dict() == {'1': 1.0}

# === Segment 3 ===
def test_state_preparation_from_label_plus_s3_1():
    """A label containing '+' must apply an H gate on the corresponding qubit.

    For the label '+', the original code applies an HGate (since param == "+"),
    producing the state |+> = (|0> + |1>)/sqrt(2). The mutant checks
    param == "-" instead, so no H gate is applied and the state remains |0>.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    gate = StatePreparation('+')
    state = Statevector(gate.definition)
    probs = state.probabilities_dict()
    assert set(probs.keys()) == {'0', '1'}
    assert abs(probs['0'] - 0.5) < 1e-09
    assert abs(probs['1'] - 0.5) < 1e-09

# === Segment 4 ===
def test_state_preparation_from_label_r_imaginary_s4_1():
    """A label containing 'r' must prepare the |+i> state.

    For the label 'r', the original code applies H then S, producing
    |+i> = (|0> + i|1>)/sqrt(2). The mutant replaces S with Sdg, producing
    |-i> = (|0> - i|1>)/sqrt(2). These differ in the relative phase of the
    |1> amplitude, so the statevectors are not equal.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    gate = StatePreparation('r')
    state = Statevector(gate.definition)
    expected = np.array([1.0, 1j]) / np.sqrt(2)
    assert np.allclose(state.data, expected)

# === Segment 5 ===
def test_state_preparation_from_label_l_imaginary_s5_1():
    """A label containing 'l' must prepare the |-i> state.

    For the label 'l', the original code applies H then Sdg, producing
    |-i> = (|0> - i|1>)/sqrt(2). The mutant replaces Sdg with S, producing
    |+i> = (|0> + i|1>)/sqrt(2). These differ in the relative phase of the
    |1> amplitude, so the statevectors are not equal.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    gate = StatePreparation('l')
    state = Statevector(gate.definition)
    expected = np.array([1.0, -1j]) / np.sqrt(2)
    assert np.allclose(state.data, expected)

# === Segment 6 ===
def test_state_preparation_from_int_bit_order_s6_1():
    """Integer state preparation must map the LSB to qubit 0.

    For params=1 with 2 qubits, the original code reverses the bit string
    ("01" -> "10"), so qubit 0 gets bit '1' and qubit 1 gets bit '0',
    producing the state |01> (index 1). The mutant omits the reversal,
    so qubit 0 gets '0' and qubit 1 gets '1', producing |10> (index 2).
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    gate = StatePreparation(1, num_qubits=2)
    state = Statevector(gate.definition)
    assert state.probabilities_dict() == {'01': 1.0}

# === Segment 7 ===
def test_state_preparation_from_int_zero_bit_s7_1():
    """Integer state preparation must not apply X for bits equal to '0'.

    For params=2 with 2 qubits, the original code produces the bit string
    "10" (binary of 2), reversed to "01", so qubit 0 gets bit '0' (no X)
    and qubit 1 gets bit '1' (X applied), yielding |10> (index 2).

    The mutant flips the condition to `bit == "0"`, so it applies X on
    qubit 0 (bit '0') and skips X on qubit 1 (bit '1'), yielding |01>
    (index 1). These are different states, so the test kills the mutant.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    gate = StatePreparation(2, num_qubits=2)
    state = Statevector(gate.definition)
    assert state.probabilities_dict() == {'10': 1.0}

# === Segment 8 ===
def test_state_preparation_inverse_definition_s8_1():
    """Inverse StatePreparation must invert its definition.

    The mutant flips the condition in `_define_synthesis_isom` from
    `if self._inverse is True:` to `if self._inverse is False:`, so the
    definition is inverted exactly when it should NOT be (and vice versa).

    For a non-inverse StatePreparation built from a statevector, the
    original returns the isometry definition unchanged, while the mutant
    returns its inverse. These produce different statevectors, so the
    test kills the mutant.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    params = np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2)
    gate = StatePreparation(params)
    state = Statevector(gate.definition)
    expected = np.array([1.0, 1.0, 0.0, 0.0]) / np.sqrt(2)
    assert np.allclose(state.data, expected)

# === Segment 9 ===
def test_state_preparation_complex_amplitudes_s9_1_s9_1():
    """StatePreparation from a statevector with complex amplitudes must
    preserve those amplitudes.

    The mutant replaces `return complex(parameter.item())` with `return None`
    in the parameter-conversion helper. When preparing a state from a
    statevector containing genuinely complex amplitudes, the original code
    converts each amplitude to a Python complex number, while the mutant
    returns None, which either raises an error or produces an incorrect
    statevector. The test checks that the resulting statevector matches the
    input amplitudes.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    params = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    gate = StatePreparation(params)
    state = Statevector(gate.definition)
    expected = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    assert np.allclose(state.data, expected)

# === Segment 10 ===
def test_state_preparation_complex_amplitudes_s9_2_s10_1():
    """StatePreparation from a statevector with complex amplitudes must
    preserve those amplitudes.

    The mutant replaces `return complex(parameter.item())` with
    `return StatePreparation` in the parameter-conversion helper. When
    preparing a state from a statevector containing genuinely complex
    amplitudes, the original code converts each amplitude to a Python
    complex number, while the mutant returns the StatePreparation class
    object, which either raises an error or produces an incorrect
    statevector. The test checks that the resulting statevector matches
    the input amplitudes.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    params = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    gate = StatePreparation(params)
    state = Statevector(gate.definition)
    expected = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    assert np.allclose(state.data, expected)

# === Segment 11 ===
def test_state_preparation_complex_amplitudes_s9_3_s11_1():
    """StatePreparation from a statevector with complex amplitudes must
    preserve those amplitudes as complex scalars in the synthesized
    definition.

    The mutant replaces `return complex(parameter.item())` with
    `return StatePreparation(self._params_arg)` in the parameter-conversion
    helper used by `_define_synthesis_isom`. The original converts each
    amplitude to a Python complex number, while the mutant returns a
    StatePreparation instance. This changes the type of the parameters
    stored in the resulting definition's gates. The test checks that the
    resulting statevector matches the input amplitudes and that no gate
    parameter is a StatePreparation instance.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    params = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    gate = StatePreparation(params)
    state = Statevector(gate.definition)
    expected = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    assert np.allclose(state.data, expected)
    for instruction in gate.definition.data:
        for param in instruction.operation.params:
            assert not isinstance(param, StatePreparation)

# === Segment 12 ===
def test_state_preparation_complex_amplitudes_kills_mutant_s12_1():
    """Kill the mutant that replaces `return complex(parameter.item())` with
    `return StatePreparation(self._params_arg, num_qubits=num_qubits)`.

    The original helper converts each amplitude to a Python complex scalar,
    so the synthesized Isometry definition contains numeric parameters and
    the resulting statevector matches the input. The mutant instead returns
    a StatePreparation instance, which is not a valid numeric parameter and
    causes the synthesis to fail or produce a wrong statevector.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    params = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    gate = StatePreparation(params)
    state = Statevector(gate.definition)
    expected = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    assert np.allclose(state.data, expected)
    for instruction in gate.definition.data:
        for param in instruction.operation.params:
            assert not isinstance(param, StatePreparation)
            assert isinstance(param, (int, float, complex, np.number))

# === Segment 13 ===
def test_state_preparation_complex_amplitude_param_type_s13_1():
    """Kill the mutant replacing `return complex(parameter.item())` with
    `return StatePreparation(self._params_arg, num_qubits=num_qubits, ...)`.

    The original helper converts each amplitude to a Python complex scalar,
    so the synthesized Isometry definition contains numeric parameters.
    The mutant instead returns a StatePreparation instance, which is not a
    valid numeric parameter. This test inspects the parameter types of the
    gates in the synthesized definition to detect the mutation.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    params = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    gate = StatePreparation(params)
    state = Statevector(gate.definition)
    expected = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    assert np.allclose(state.data, expected)
    for instruction in gate.definition.data:
        for param in instruction.operation.params:
            assert not isinstance(param, StatePreparation)
            assert isinstance(param, (int, float, complex, np.number))

# === Segment 14 ===
def test_state_preparation_amplitude_is_complex_scalar_s14_1():
    """Kill the mutant replacing `return complex(parameter.item())` with
    `return StatePreparation(self._params_arg, num_qubits=num_qubits, ...)`.

    The original helper converts each amplitude to a Python complex scalar,
    so the synthesized Isometry definition contains numeric parameters.
    The mutant instead returns a StatePreparation instance, which is not a
    valid numeric parameter. This test inspects the parameter types of the
    gates in the synthesized definition to detect the mutation.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    params = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    gate = StatePreparation(params)
    state = Statevector(gate.definition)
    expected = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    assert np.allclose(state.data, expected)
    for instruction in gate.definition.data:
        for param in instruction.operation.params:
            assert not isinstance(param, StatePreparation)
            assert isinstance(param, (int, float, complex, np.number))

# === Segment 15 ===
def test_state_preparation_synthesis_uses_numeric_parameters_s15_1():
    """Kill the mutant replacing `return complex(parameter.item())` with a
    StatePreparation construction.

    The original helper converts each amplitude to a Python complex scalar,
    so the synthesized definition (and any nested definitions) contains only
    numeric parameters (scalars or numeric arrays). The mutant returns a
    StatePreparation instance, which is not a valid numeric parameter. This
    test recursively inspects all parameters in the synthesized definition
    (including nested gate definitions) to detect the mutation.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    params = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    gate = StatePreparation(params)

    def iter_params(circuit, seen=None):
        if seen is None:
            seen = set()
        if id(circuit) in seen:
            return
        seen.add(id(circuit))
        for instruction in circuit.data:
            for param in instruction.operation.params:
                yield param
            if instruction.operation.definition is not None:
                yield from iter_params(instruction.operation.definition, seen)
    for param in iter_params(gate.definition):
        assert not isinstance(param, StatePreparation), f'StatePreparation instance found as a gate parameter: {param!r}'
        if isinstance(param, np.ndarray):
            assert np.issubdtype(param.dtype, np.number), f'Non-numeric array parameter of dtype {param.dtype}: {param!r}'
        else:
            assert isinstance(param, (int, float, complex, np.number)), f'Non-numeric gate parameter of type {type(param)}: {param!r}'
    state = Statevector(gate.definition)
    assert np.allclose(state.data, params)

# === Segment 16 ===
def test_state_preparation_synthesis_parameter_types_s16_1():
    """Kill the mutant replacing `return complex(parameter.item())` with a
    StatePreparation construction.

    The original helper converts each amplitude to a Python complex scalar.
    The mutant returns a StatePreparation instance instead, which is not a
    valid numeric parameter (and references locals that only exist inside
    `inverse()`). This test exercises the synthesis path with several
    statevectors (product states, uniform superpositions, computational
    basis states, larger registers) and verifies that the resulting
    definition contains only numeric parameters and prepares the correct
    state.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    test_states = [np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2), np.array([0.5, 0.5, 0.5, 0.5j]), np.kron([1, 1j], [1, -1]) / 2, np.ones(8, dtype=complex) / np.sqrt(8), np.array([0, 0, 0, 0, 0, 0, 0, 1], dtype=complex), np.array([0.5, 0.5j, -0.5, -0.5j])]

    def iter_params(circuit, seen=None):
        if seen is None:
            seen = set()
        if id(circuit) in seen:
            return
        seen.add(id(circuit))
        for instruction in circuit.data:
            for param in instruction.operation.params:
                yield param
            if instruction.operation.definition is not None:
                yield from iter_params(instruction.operation.definition, seen)
    for params in test_states:
        gate = StatePreparation(params)
        state = Statevector(gate.definition)
        assert np.allclose(state.data, params), f'Wrong state for {params}'
        for param in iter_params(gate.definition):
            assert not isinstance(param, StatePreparation), f'StatePreparation instance found as a gate parameter: {param!r}'
            if isinstance(param, np.ndarray):
                assert np.issubdtype(param.dtype, np.number), f'Non-numeric array parameter of dtype {param.dtype}: {param!r}'
            else:
                assert isinstance(param, (int, float, complex, np.number)), f'Non-numeric gate parameter of type {type(param)}: {param!r}'

# === Segment 17 ===
def test_state_preparation_label_none_uses_default_label_s17_1():
    """Kill the mutant `if label is None:` -> `if label == None:`.

    With the original code, passing `label=None` (the default) selects the
    default label ("State Preparation" / "State Preparation Dg"). The mutant
    uses `==` instead of `is`, which for a plain `None` still evaluates True,
    so we need a label object whose `__eq__` returns True when compared to
    None but which is not None itself. Such an object must NOT be treated as
    "no label" by the original code (which uses identity), but WILL be
    treated as "no label" by the mutant (which uses equality).
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    import numpy as np

    class NoneLike:

        def __eq__(self, other):
            return other is None

        def __hash__(self):
            return 0

        def __str__(self):
            return 'custom-label'
    params = np.array([1.0, 0.0], dtype=complex)
    label = NoneLike()
    gate = StatePreparation(params, label=label)
    assert gate.label is label, f'Expected the custom label object to be preserved, got {gate.label!r}'
    assert gate.label != 'State Preparation', f'Mutant detected: default label was used instead of custom label'

# === Segment 18 ===
def test_state_preparation_definition_params_are_numeric_s18_1():
    """Kill the mutant `return complex(parameter.item())` -> `return None`.

    The original code converts each numeric parameter of the synthesized
    isometry into a Python complex number. The mutant returns None instead,
    which would leave None values in the gate parameters of the resulting
    definition. We build a StatePreparation from a statevector that requires
    the isometry synthesis path and assert that no parameter in the
    definition is None.
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    import numpy as np
    params = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    gate = StatePreparation(params)

    def iter_params(circuit, seen=None):
        if seen is None:
            seen = set()
        if id(circuit) in seen:
            return
        seen.add(id(circuit))
        for instruction in circuit.data:
            for param in instruction.operation.params:
                yield param
            if instruction.operation.definition is not None:
                yield from iter_params(instruction.operation.definition, seen)
    found_any = False
    for param in iter_params(gate.definition):
        found_any = True
        assert param is not None, 'Mutant detected: a gate parameter is None instead of a numeric value'
        if isinstance(param, np.ndarray):
            assert np.issubdtype(param.dtype, np.number), f'Expected numeric array parameter, got dtype {param.dtype}'
        else:
            assert isinstance(param, (int, float, complex, np.number)), f'Expected numeric parameter, got {type(param)}: {param!r}'
    assert found_any, 'Expected the definition to contain at least one parameter'

# === Segment 19 ===
def test_state_preparation_definition_params_are_complex_s19_1():
    """Kill the mutant `return complex(parameter.item())` -> `return StatePreparation`.

    The original code converts each numeric parameter of the synthesized
    isometry into a Python complex number. The mutant returns the
    StatePreparation class object instead, which would leave class objects
    in the gate parameters of the resulting definition. We build a
    StatePreparation from a statevector that requires the isometry synthesis
    path and assert that every parameter in the definition is a numeric
    value (not a class/type object).
    """
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    import numpy as np
    params = np.array([1.0, 1j, 0.0, 0.0]) / np.sqrt(2)
    gate = StatePreparation(params)

    def iter_params(circuit, seen=None):
        if seen is None:
            seen = set()
        if id(circuit) in seen:
            return
        seen.add(id(circuit))
        for instruction in circuit.data:
            for param in instruction.operation.params:
                yield param
            if instruction.operation.definition is not None:
                yield from iter_params(instruction.operation.definition, seen)
    found_any = False
    for param in iter_params(gate.definition):
        found_any = True
        assert not isinstance(param, type), f'Mutant detected: parameter is a class/type object {param!r} instead of a numeric value'
        if isinstance(param, np.ndarray):
            assert np.issubdtype(param.dtype, np.number), f'Expected numeric array parameter, got dtype {param.dtype}'
        else:
            assert isinstance(param, (int, float, complex, np.number)), f'Expected numeric parameter, got {type(param)}: {param!r}'
    assert found_any, 'Expected the definition to contain at least one parameter'

# === Segment 20 ===
def test_state_preparation_isometry_params_are_complex_values_s20_1():
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    target = np.array([1, 1j, 0, 0], dtype=complex) / np.sqrt(2)
    gate = StatePreparation(target)
    sv = Statevector.from_instruction(gate.definition)
    assert np.allclose(sv.data, target), f'State preparation produced wrong state: {sv.data} vs {target}'

    def iter_params(circuit, seen=None):
        if seen is None:
            seen = set()
        if id(circuit) in seen:
            return
        seen.add(id(circuit))
        for instruction in circuit.data:
            for param in instruction.operation.params:
                yield param
            if instruction.operation.definition is not None:
                yield from iter_params(instruction.operation.definition, seen)
    found = False
    for param in iter_params(gate.definition):
        found = True
        assert not isinstance(param, StatePreparation), f'Mutant detected: parameter is a StatePreparation instance: {param!r}'
        if isinstance(param, np.ndarray):
            assert np.issubdtype(param.dtype, np.number), f'Expected numeric array parameter, got dtype {param.dtype}'
        else:
            assert isinstance(param, (int, float, complex, np.number)), f'Expected numeric parameter, got {type(param)}: {param!r}'
    assert found, 'Expected parameters in the definition'

# === Segment 21 ===
def test_state_preparation_isometry_parameters_are_numeric_scalars_s21_1():
    """Kill mutant that returns StatePreparation instead of complex(parameter.item())."""
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    target = np.array([1, 1j, 0, 0], dtype=complex) / np.sqrt(2)
    gate = StatePreparation(target)
    sv = Statevector.from_instruction(gate.definition)
    assert np.allclose(sv.data, target), f'State preparation produced wrong state: {sv.data} vs {target}'

    def iter_params(circuit, seen=None):
        if seen is None:
            seen = set()
        if id(circuit) in seen:
            return
        seen.add(id(circuit))
        for instruction in circuit.data:
            for param in instruction.operation.params:
                yield param
            if instruction.operation.definition is not None:
                yield from iter_params(instruction.operation.definition, seen)
    found = False
    for param in iter_params(gate.definition):
        found = True
        if isinstance(param, np.ndarray):
            assert np.issubdtype(param.dtype, np.number), f'Expected numeric array parameter, got dtype {param.dtype}'
        else:
            assert isinstance(param, (int, float, complex, np.number)), f'Expected numeric scalar parameter, got {type(param)}: {param!r}'
        assert not hasattr(param, 'definition'), f'Parameter looks like a Gate/StatePreparation: {param!r}'
    assert found, 'Expected parameters in the definition'

# === Segment 22 ===
def test_state_preparation_isometry_definition_parameters_are_numeric_s22_1():
    """Kill mutant returning StatePreparation instead of complex(parameter.item())."""
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    import numpy as np
    target = np.array([0.5, 0.5j, -0.5, 0.5], dtype=complex)
    gate = StatePreparation(target)
    sv = Statevector.from_instruction(gate.definition)
    assert np.allclose(sv.data, target), f'State preparation produced wrong state: {sv.data} vs {target}'

    def iter_params(circuit, seen=None):
        if seen is None:
            seen = set()
        if id(circuit) in seen:
            return
        seen.add(id(circuit))
        for instruction in circuit.data:
            for param in instruction.operation.params:
                yield param
            if instruction.operation.definition is not None:
                yield from iter_params(instruction.operation.definition, seen)
    found = False
    for param in iter_params(gate.definition):
        found = True
        assert not isinstance(param, StatePreparation), f'Mutant detected: parameter is a StatePreparation instance: {param!r}'
        if isinstance(param, np.ndarray):
            assert np.issubdtype(param.dtype, np.number), f'Expected numeric array parameter, got dtype {param.dtype}'
        else:
            assert isinstance(param, (int, float, complex, np.number)), f'Expected numeric parameter, got {type(param)}: {param!r}'
    assert found, 'Expected parameters in the definition'

# === Segment 23 ===
def test_state_preparation_inverse_preserves_custom_label_s23_1():
    """Kill mutant that drops the custom label when inverting StatePreparation."""
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    gate = StatePreparation([1, 0], label='my_custom_label')
    assert gate.label == 'my_custom_label'
    inverted = gate.inverse()
    assert inverted.label == 'my_custom_label Dg', f'Expected custom label preserved on inverse, got {inverted.label!r}'
    default_gate = StatePreparation([1, 0])
    assert default_gate.inverse().label == 'State Preparation Dg'

# === Segment 24 ===
def test_state_preparation_inverse_does_not_renormalize_s24_1():
    """Kill mutant that passes normalize=True in inverse(), silently renormalizing."""
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.exceptions import QiskitError
    import numpy as np
    import pytest
    raw = np.array([1.0, 1.0], dtype=complex)
    gate = StatePreparation(raw, normalize=True)
    assert gate is not None
    with pytest.raises(QiskitError):
        gate.inverse()

# === Segment 25 ===
def test_state_preparation_isometry_params_are_complex_s25_1():
    """Kill mutant returning StatePreparation instead of complex(parameter.item())."""
    from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation
    from qiskit.quantum_info import Statevector
    from qiskit.circuit.gate import Gate
    import numpy as np
    target = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.complex128)
    gate = StatePreparation(target)

    def all_params(circuit, seen=None):
        if seen is None:
            seen = set()
        if id(circuit) in seen:
            return
        seen.add(id(circuit))
        for inst in circuit.data:
            for p in inst.operation.params:
                yield p
            if inst.operation.definition is not None:
                yield from all_params(inst.operation.definition, seen)
    params = list(all_params(gate.definition))
    assert params, 'Expected parameters in definition'
    for p in params:
        assert not isinstance(p, StatePreparation), f'Parameter is a StatePreparation: {p!r}'
        assert not isinstance(p, Gate), f'Parameter is a Gate: {p!r}'
    sv = Statevector.from_instruction(gate.definition)
    assert np.allclose(sv.data, target), f'Got {sv.data}, expected {target}'
