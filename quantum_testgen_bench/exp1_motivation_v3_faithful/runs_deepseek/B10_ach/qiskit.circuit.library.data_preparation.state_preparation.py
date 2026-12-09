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

def test_state_preparation_from_label_basic_s0_1_s0_1():
    gate = StatePreparation('01')
    assert gate.num_qubits == 2
    assert gate.name == 'state_preparation'
    assert gate.label == 'State Preparation'
    assert gate.definition is not None

def test_state_preparation_from_label_all_symbols_s0_2_s0_2():
    gate = StatePreparation('01+-lr')
    assert gate.num_qubits == 6
    assert gate.definition is not None

def test_state_preparation_from_int_s0_3_s0_3():
    gate = StatePreparation(3, num_qubits=2)
    assert gate.num_qubits == 2
    assert gate.definition is not None

def test_state_preparation_from_int_infers_num_qubits_s0_4_s0_4():
    gate = StatePreparation(4)
    assert gate.num_qubits == 3

def test_state_preparation_from_statevector_s0_5_s0_5():
    sv = Statevector([1, 0, 0, 0])
    gate = StatePreparation(sv)
    assert gate.num_qubits == 2
    assert gate.definition is not None

def test_state_preparation_from_list_s0_6_s0_6():
    gate = StatePreparation([1, 0, 0, 0])
    assert gate.num_qubits == 2

def test_state_preparation_from_numpy_array_s0_7_s0_7():
    gate = StatePreparation(np.array([1, 0, 0, 0], dtype=complex))
    assert gate.num_qubits == 2

def test_state_preparation_normalize_s0_8_s0_8():
    gate = StatePreparation([1, 1], normalize=True)
    assert gate.num_qubits == 1
    assert np.isclose(abs(gate.params[0]), 1 / math.sqrt(2))

def test_state_preparation_inverse_flag_s0_9_s0_9():
    gate = StatePreparation('01', inverse=True)
    assert gate.name == 'state_preparation_dg'
    assert gate.label == 'State Preparation Dg'

def test_state_preparation_custom_label_s0_10_s0_10():
    gate = StatePreparation('01', label='my_label')
    assert gate.label == 'my_label'

def test_state_preparation_custom_label_inverse_s0_11_s0_11():
    gate = StatePreparation('01', label='my_label', inverse=True)
    assert gate.label == 'my_label Dg'

def test_state_preparation_num_qubits_with_non_int_raises_s0_12_s0_12():
    with pytest.raises(QiskitError):
        StatePreparation([1, 0], num_qubits=1)

def test_state_preparation_unnormalized_raises_s0_13_s0_13():
    with pytest.raises(QiskitError):
        StatePreparation([1, 1])

def test_state_preparation_bad_length_raises_s0_14_s0_14():
    with pytest.raises(QiskitError):
        StatePreparation([1, 0, 0])

def test_state_preparation_int_too_large_raises_s0_15_s0_15():
    gate = StatePreparation(7, num_qubits=2)
    with pytest.raises(QiskitError):
        gate.definition

def test_state_preparation_label_definition_has_x_s0_16_s0_16():
    gate = StatePreparation('1')
    assert gate.definition is not None
    assert gate.definition.num_qubits == 1

def test_state_preparation_int_definition_s0_17_s0_17():
    gate = StatePreparation(1, num_qubits=1)
    assert gate.definition is not None
    assert gate.definition.num_qubits == 1

def test_state_preparation_isometry_definition_s0_18_s0_18():
    gate = StatePreparation([1, 0, 0, 0])
    assert gate.definition is not None
    assert gate.definition.num_qubits == 2

def test_state_preparation_inverse_definition_s0_19_s0_19():
    gate = StatePreparation('01', inverse=True)
    assert gate.definition is not None

def test_state_preparation_inverse_method_s0_20_s0_20():
    gate = StatePreparation('01')
    inv = gate.inverse()
    assert isinstance(inv, StatePreparation)
    assert inv._inverse is True
    assert inv.name == 'state_preparation_dg'

def test_state_preparation_inverse_twice_s0_21_s0_21():
    gate = StatePreparation('01')
    inv = gate.inverse().inverse()
    assert inv._inverse is False

def test_state_preparation_inverse_from_int_keeps_num_qubits_s0_22_s0_22():
    gate = StatePreparation(3, num_qubits=2)
    inv = gate.inverse()
    assert inv.num_qubits == 2

def test_state_preparation_broadcast_arguments_ok_s0_23_s0_23():
    gate = StatePreparation('01')
    qr = QuantumRegister(2, 'q')
    qargs = [[qr[0], qr[1]]]
    result = list(gate.broadcast_arguments(qargs, []))
    assert len(result) == 1
    flat_qargs, cargs = result[0]
    assert flat_qargs == [qr[0], qr[1]]
    assert cargs == []

def test_state_preparation_broadcast_arguments_wrong_count_s0_24_s0_24():
    gate = StatePreparation('01')
    qr = QuantumRegister(3, 'q')
    qargs = [[qr[0], qr[1], qr[2]]]
    with pytest.raises(QiskitError):
        list(gate.broadcast_arguments(qargs, []))

@pytest.mark.parametrize('param', ['0', '1', '+', '-', 'l', 'r'])
def test_state_preparation_validate_parameter_valid_str_s0_25_s0_25(param):
    gate = StatePreparation('01')
    assert gate.validate_parameter(param) == param

def test_state_preparation_validate_parameter_invalid_str_s0_26_s0_26():
    gate = StatePreparation('01')
    with pytest.raises(CircuitError):
        gate.validate_parameter('x')

@pytest.mark.parametrize('param', [1, 1.5, 1 + 2j])
def test_state_preparation_validate_parameter_numeric_s0_27_s0_27(param):
    gate = StatePreparation('01')
    result = gate.validate_parameter(param)
    assert isinstance(result, complex)
    assert result == complex(param)

def test_state_preparation_validate_parameter_numpy_number_s0_28_s0_28():
    gate = StatePreparation('01')
    result = gate.validate_parameter(np.float64(0.5))
    assert isinstance(result, complex)
    assert result == complex(0.5)

def test_state_preparation_validate_parameter_invalid_type_s0_29_s0_29():
    gate = StatePreparation('01')
    with pytest.raises(CircuitError):
        gate.validate_parameter([1, 2])

def test_state_preparation_return_repeat_s0_30_s0_30():
    gate = StatePreparation('01')
    repeated = gate._return_repeat(2)
    assert repeated.name == 'state_preparation*2'
    assert repeated.num_qubits == 2

def test_get_num_qubits_from_str_s0_31_s0_31():
    gate = StatePreparation('01')
    assert gate._get_num_qubits(None, '0101') == 4

def test_get_num_qubits_from_int_no_hint_s0_32_s0_32():
    gate = StatePreparation('01')
    assert gate._get_num_qubits(None, 4) == 3

def test_get_num_qubits_from_int_with_hint_s0_33_s0_33():
    gate = StatePreparation('01')
    assert gate._get_num_qubits(5, 4) == 5

def test_get_num_qubits_from_list_s0_34_s0_34():
    gate = StatePreparation('01')
    assert gate._get_num_qubits(None, [1, 0, 0, 0]) == 2

def test_get_num_qubits_bad_length_s0_35_s0_35():
    gate = StatePreparation('01')
    with pytest.raises(QiskitError):
        gate._get_num_qubits(None, [1, 0, 0])

def test_state_preparation_label_produces_correct_state_s0_36_s0_36():
    gate = StatePreparation('1')
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    sv = Statevector(qc)
    assert np.allclose(sv.data, [0, 1])

def test_state_preparation_int_produces_correct_state_s0_37_s0_37():
    gate = StatePreparation(1, num_qubits=1)
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    sv = Statevector(qc)
    assert np.allclose(sv.data, [0, 1])

def test_state_preparation_isometry_produces_correct_state_s0_38_s0_38():
    target = np.array([1, 0, 0, 0], dtype=complex)
    gate = StatePreparation(target)
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    sv = Statevector(qc)
    assert np.allclose(sv.data, target)

def test_state_preparation_plus_label_s0_39_s0_39():
    gate = StatePreparation('+')
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    sv = Statevector(qc)
    assert np.allclose(sv.data, [1 / math.sqrt(2), 1 / math.sqrt(2)])

def test_state_preparation_minus_label_s0_40_s0_40():
    gate = StatePreparation('-')
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    sv = Statevector(qc)
    assert np.allclose(sv.data, [1 / math.sqrt(2), -1 / math.sqrt(2)])

def test_state_preparation_r_label_s0_41_s0_41():
    gate = StatePreparation('r')
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    sv = Statevector(qc)
    assert np.allclose(sv.data, [1 / math.sqrt(2), 1j / math.sqrt(2)])

def test_state_preparation_l_label_s0_42_s0_42():
    gate = StatePreparation('l')
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    sv = Statevector(qc)
    assert np.allclose(sv.data, [1 / math.sqrt(2), -1j / math.sqrt(2)])

def test_state_preparation_inverse_undoes_preparation_s0_43_s0_43():
    gate = StatePreparation('1')
    inv = gate.inverse()
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    qc.append(inv, [0])
    sv = Statevector(qc)
    assert np.allclose(sv.data, [1, 0])

def test_uniform_superposition_default_s0_44_s0_44():
    gate = UniformSuperpositionGate()
    assert gate.num_qubits == 1
    assert gate.name == 'USup'
    assert gate.params == [2]

def test_uniform_superposition_power_of_two_s0_45_s0_45():
    gate = UniformSuperpositionGate(4)
    assert gate.num_qubits == 2
    assert gate.definition is not None

def test_uniform_superposition_non_power_of_two_s0_46_s0_46():
    gate = UniformSuperpositionGate(3)
    assert gate.num_qubits == 2
    assert gate.definition is not None

def test_uniform_superposition_explicit_num_qubits_s0_47_s0_47():
    gate = UniformSuperpositionGate(3, num_qubits=3)
    assert gate.num_qubits == 3

def test_uniform_superposition_invalid_num_superpos_states_s0_48_s0_48():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(1)

def test_uniform_superposition_invalid_num_qubits_s0_49_s0_49():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(8, num_qubits=2)

def test_uniform_superposition_produces_correct_state_power_of_two_s0_50_s0_50():
    gate = UniformSuperpositionGate(4)
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    sv = Statevector(qc)
    expected = np.ones(4) / 2
    assert np.allclose(sv.data, expected)

def test_uniform_superposition_produces_correct_state_non_power_of_two_s0_51_s0_51():
    gate = UniformSuperpositionGate(3)
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    sv = Statevector(qc)
    expected = np.array([1, 1, 1, 0], dtype=complex) / math.sqrt(3)
    assert np.allclose(sv.data, expected)

def test_uniform_superposition_larger_non_power_of_two_s0_52_s0_52():
    gate = UniformSuperpositionGate(5)
    qc = QuantumCircuit(3)
    qc.append(gate, [0, 1, 2])
    sv = Statevector(qc)
    expected = np.zeros(8, dtype=complex)
    expected[:5] = 1 / math.sqrt(5)
    assert np.allclose(sv.data, expected)
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.exceptions import CircuitError
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Statevector
from qiskit.quantum_info.operators import Operator
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation, UniformSuperpositionGate

def test_state_preparation_default_label_and_name_s1_1_s0_53():
    sp = StatePreparation([1, 0])
    assert sp.label == 'State Preparation'
    assert sp.name == 'state_preparation'

def test_state_preparation_inverse_label_and_name_s1_2_s0_54():
    sp = StatePreparation([1, 0], inverse=True)
    assert sp.label == 'State Preparation Dg'
    assert sp.name == 'state_preparation_dg'

def test_state_preparation_custom_label_inverse_appends_dg_s1_3_s0_55():
    sp = StatePreparation([1, 0], inverse=True, label='MyPrep')
    assert sp.label == 'MyPrep Dg'

def test_state_preparation_custom_label_forward_unchanged_s1_4_s0_56():
    sp = StatePreparation([1, 0], label='MyPrep')
    assert sp.label == 'MyPrep'

def test_num_qubits_with_non_int_params_raises_s1_5_s0_57():
    with pytest.raises(QiskitError):
        StatePreparation([1, 0], num_qubits=1)

def test_num_qubits_with_string_params_raises_s1_6_s0_58():
    with pytest.raises(QiskitError):
        StatePreparation('01', num_qubits=2)

def test_num_qubits_with_statevector_params_raises_s1_7_s0_59():
    sv = Statevector([1, 0])
    with pytest.raises(QiskitError):
        StatePreparation(sv, num_qubits=1)

def test_unnormalized_params_raises_without_normalize_s1_8_s0_60():
    with pytest.raises(QiskitError):
        StatePreparation([1, 1])

def test_normalize_flag_accepts_unnormalized_s1_9_s0_61():
    sp = StatePreparation([1, 1], normalize=True)
    assert sp.num_qubits == 1
    sv = Statevector(sp.definition)
    assert math.isclose(np.linalg.norm(sv.data), 1.0, abs_tol=1e-09)

def test_normalize_flag_with_zero_vector_raises_s1_10_s0_62():
    with pytest.raises((QiskitError, ZeroDivisionError, ValueError, FloatingPointError)):
        sp = StatePreparation([0, 0], normalize=True)
        _ = sp.definition

def test_statevector_input_uses_data_s1_11_s0_63():
    sv = Statevector([1, 0, 0, 0])
    sp = StatePreparation(sv)
    assert sp.num_qubits == 2

def test_statevector_input_inverse_roundtrip_s1_12_s0_64():
    sv = Statevector([1 / math.sqrt(2), 1 / math.sqrt(2)])
    sp = StatePreparation(sv)
    sp_dg = sp.inverse()
    assert sp_dg.inverse().label == sp.label

def test_int_input_num_qubits_inferred_s1_13_s0_65():
    sp = StatePreparation(3)
    assert sp.num_qubits == 2

def test_int_input_with_explicit_num_qubits_s1_14_s0_66():
    sp = StatePreparation(1, num_qubits=3)
    assert sp.num_qubits == 3

def test_int_input_too_large_for_num_qubits_raises_s1_15_s0_67():
    sp = StatePreparation(7, num_qubits=2)
    with pytest.raises(QiskitError):
        sp.definition

def test_string_label_num_qubits_from_length_s1_16_s0_68():
    sp = StatePreparation('01')
    assert sp.num_qubits == 2

def test_string_label_all_symbols_s1_17_s0_69():
    sp = StatePreparation('01+-lr')
    assert sp.num_qubits == 6
    _ = sp.definition

def test_string_label_inverse_s1_18_s0_70():
    sp = StatePreparation('01', inverse=True)
    assert sp.name == 'state_preparation_dg'
    _ = sp.definition

def test_non_power_of_two_length_raises_s1_19_s0_71():
    with pytest.raises(QiskitError):
        StatePreparation([1, 0, 0])

def test_single_element_statevector_raises_s1_20_s0_72():
    with pytest.raises(QiskitError):
        StatePreparation([1])

def test_inverse_toggles_inverse_flag_s1_21_s0_73():
    sp = StatePreparation([1, 0])
    sp_dg = sp.inverse()
    assert sp_dg._inverse is True
    assert sp_dg.inverse()._inverse is False

def test_inverse_preserves_custom_label_s1_22_s0_74():
    sp = StatePreparation([1, 0], label='Custom')
    sp_dg = sp.inverse()
    assert sp_dg.label == 'Custom Dg'

def test_inverse_default_label_becomes_none_s1_23_s0_75():
    sp = StatePreparation([1, 0])
    sp_dg = sp.inverse()
    assert sp_dg.label == 'State Preparation Dg'

def test_inverse_of_int_preserves_num_qubits_s1_24_s0_76():
    sp = StatePreparation(1, num_qubits=3)
    sp_dg = sp.inverse()
    assert sp_dg.num_qubits == 3

def test_broadcast_arguments_correct_count_s1_25_s0_77():
    sp = StatePreparation([1, 0, 0, 0])
    qr = QuantumRegister(2, 'q')
    qargs = [[qr[0], qr[1]]]
    results = list(sp.broadcast_arguments(qargs, []))
    assert len(results) == 1
    flat, cargs = results[0]
    assert flat == [qr[0], qr[1]]
    assert cargs == []

def test_broadcast_arguments_wrong_count_raises_s1_26_s0_78():
    sp = StatePreparation([1, 0, 0, 0])
    qr = QuantumRegister(3, 'q')
    qargs = [[qr[0], qr[1], qr[2]]]
    with pytest.raises(QiskitError):
        list(sp.broadcast_arguments(qargs, []))

def test_validate_parameter_valid_strings_s1_27_s0_79():
    sp = StatePreparation([1, 0])
    for s in ['0', '1', '+', '-', 'l', 'r']:
        assert sp.validate_parameter(s) == s

def test_validate_parameter_invalid_string_raises_s1_28_s0_80():
    sp = StatePreparation([1, 0])
    with pytest.raises(CircuitError):
        sp.validate_parameter('x')

def test_validate_parameter_int_float_complex_s1_29_s0_81():
    sp = StatePreparation([1, 0])
    assert sp.validate_parameter(1) == complex(1)
    assert sp.validate_parameter(1.5) == complex(1.5)
    assert sp.validate_parameter(1 + 2j) == complex(1 + 2j)

def test_validate_parameter_numpy_number_s1_30_s0_82():
    sp = StatePreparation([1, 0])
    assert sp.validate_parameter(np.int32(3)) == complex(3)
    assert sp.validate_parameter(np.float64(2.5)) == complex(2.5)

def test_validate_parameter_invalid_type_raises_s1_31_s0_83():
    sp = StatePreparation([1, 0])
    with pytest.raises(CircuitError):
        sp.validate_parameter([1, 2])

def test_return_repeat_creates_gate_s1_32_s0_84():
    sp = StatePreparation([1, 0])
    rep = sp._return_repeat(2)
    assert rep.name == 'state_preparation*2'
    assert rep.num_qubits == sp.num_qubits

def test_uniform_superposition_default_s1_33_s0_85():
    gate = UniformSuperpositionGate()
    assert gate.num_qubits == 1
    assert gate.params == [2]

def test_uniform_superposition_invalid_num_states_s1_34_s0_86():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(num_superpos_states=1)
    with pytest.raises(ValueError):
        UniformSuperpositionGate(num_superpos_states=0)
    with pytest.raises(ValueError):
        UniformSuperpositionGate(num_superpos_states=-5)

def test_uniform_superposition_num_qubits_too_small_s1_35_s0_87():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(num_superpos_states=8, num_qubits=2)

def test_uniform_superposition_num_qubits_exact_s1_36_s0_88():
    gate = UniformSuperpositionGate(num_superpos_states=8, num_qubits=3)
    assert gate.num_qubits == 3

def test_uniform_superposition_num_qubits_larger_s1_37_s0_89():
    gate = UniformSuperpositionGate(num_superpos_states=4, num_qubits=5)
    assert gate.num_qubits == 5

def test_uniform_superposition_power_of_two_definition_s1_38_s0_90():
    gate = UniformSuperpositionGate(num_superpos_states=4)
    defn = gate.definition
    assert defn.num_qubits == 2
    ops = defn.data
    assert len(ops) == 2

def test_uniform_superposition_non_power_of_two_definition_s1_39_s0_91():
    gate = UniformSuperpositionGate(num_superpos_states=3)
    defn = gate.definition
    assert defn.num_qubits == 2
    sv = Statevector(defn)
    probs = np.abs(sv.data) ** 2
    assert math.isclose(probs[0], 1 / 3, abs_tol=1e-09)
    assert math.isclose(probs[1], 1 / 3, abs_tol=1e-09)
    assert math.isclose(probs[2], 1 / 3, abs_tol=1e-09)
    assert math.isclose(probs[3], 0.0, abs_tol=1e-09)

def test_uniform_superposition_odd_number_s1_40_s0_92():
    gate = UniformSuperpositionGate(num_superpos_states=5)
    defn = gate.definition
    sv = Statevector(defn)
    probs = np.abs(sv.data) ** 2
    for i in range(5):
        assert math.isclose(probs[i], 1 / 5, abs_tol=1e-09)
    for i in range(5, 8):
        assert math.isclose(probs[i], 0.0, abs_tol=1e-09)

def test_uniform_superposition_large_non_power_of_two_s1_41_s0_93():
    gate = UniformSuperpositionGate(num_superpos_states=6)
    defn = gate.definition
    sv = Statevector(defn)
    probs = np.abs(sv.data) ** 2
    for i in range(6):
        assert math.isclose(probs[i], 1 / 6, abs_tol=1e-09)
    for i in range(6, 8):
        assert math.isclose(probs[i], 0.0, abs_tol=1e-09)

def test_uniform_superposition_num_qubits_float_raises_s1_42_s0_94():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(num_superpos_states=4, num_qubits=2.5)

def test_state_preparation_definition_is_unitary_s1_43_s0_95():
    sp = StatePreparation([1 / math.sqrt(2), 1 / math.sqrt(2)])
    op = Operator(sp.definition)
    assert op.is_unitary()

def test_state_preparation_inverse_definition_is_inverse_s1_44_s0_96():
    sp = StatePreparation([1 / math.sqrt(2), 1 / math.sqrt(2)])
    sp_dg = sp.inverse()
    op = Operator(sp.definition)
    op_dg = Operator(sp_dg.definition)
    product = op_dg @ op
    assert np.allclose(product.data, np.eye(2), atol=1e-09)

def test_state_preparation_string_definition_s1_45_s0_97():
    sp = StatePreparation('1')
    defn = sp.definition
    sv = Statevector(defn)
    assert np.allclose(sv.data, [0, 1], atol=1e-09)

def test_state_preparation_string_plus_definition_s1_46_s0_98():
    sp = StatePreparation('+')
    defn = sp.definition
    sv = Statevector(defn)
    expected = np.array([1, 1]) / math.sqrt(2)
    assert np.allclose(sv.data, expected, atol=1e-09)

def test_state_preparation_string_minus_definition_s1_47_s0_99():
    sp = StatePreparation('-')
    defn = sp.definition
    sv = Statevector(defn)
    expected = np.array([1, -1]) / math.sqrt(2)
    assert np.allclose(sv.data, expected, atol=1e-09)

def test_state_preparation_string_r_definition_s1_48_s0_100():
    sp = StatePreparation('r')
    defn = sp.definition
    sv = Statevector(defn)
    expected = np.array([1, 1j]) / math.sqrt(2)
    assert np.allclose(sv.data, expected, atol=1e-09)

def test_state_preparation_string_l_definition_s1_49_s0_101():
    sp = StatePreparation('l')
    defn = sp.definition
    sv = Statevector(defn)
    expected = np.array([1, -1j]) / math.sqrt(2)
    assert np.allclose(sv.data, expected, atol=1e-09)

def test_state_preparation_int_definition_s1_50_s0_102():
    sp = StatePreparation(2, num_qubits=2)
    defn = sp.definition
    sv = Statevector(defn)
    assert np.allclose(sv.data, [0, 0, 1, 0], atol=1e-09)

# === Segment 1 ===
import math
import numpy as np
import pytest
from qiskit.circuit.library.data_preparation.state_preparation import UniformSuperpositionGate
from qiskit.quantum_info import Statevector

def test_uniform_superposition_non_power_of_two_loop_denominator_s1_mutant_s1_1():
    gate = UniformSuperpositionGate(num_superpos_states=7)
    defn = gate.definition
    sv = Statevector(defn)
    probs = np.abs(sv.data) ** 2
    for i in range(7):
        assert math.isclose(probs[i], 1 / 7, abs_tol=1e-09)
    for i in range(7, 8):
        assert math.isclose(probs[i], 0.0, abs_tol=1e-09)

def test_uniform_superposition_non_power_of_two_loop_denominator_s1_mutant_11_s1_2():
    gate = UniformSuperpositionGate(num_superpos_states=11)
    defn = gate.definition
    sv = Statevector(defn)
    probs = np.abs(sv.data) ** 2
    for i in range(11):
        assert math.isclose(probs[i], 1 / 11, abs_tol=1e-09)
    for i in range(11, 16):
        assert math.isclose(probs[i], 0.0, abs_tol=1e-09)

def test_uniform_superposition_non_power_of_two_loop_denominator_s1_mutant_13_s1_3():
    gate = UniformSuperpositionGate(num_superpos_states=13)
    defn = gate.definition
    sv = Statevector(defn)
    probs = np.abs(sv.data) ** 2
    for i in range(13):
        assert math.isclose(probs[i], 1 / 13, abs_tol=1e-09)
    for i in range(13, 16):
        assert math.isclose(probs[i], 0.0, abs_tol=1e-09)
