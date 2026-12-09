# === Segment 0 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.gate import Gate
from qiskit.circuit.exceptions import CircuitError
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Statevector
from qiskit.quantum_info.operators import Operator
from qiskit.circuit.library.data_preparation.state_preparation import StatePreparation, UniformSuperpositionGate

def _statevector_of(gate):
    """Return the Statevector produced by applying gate to |0...0>."""
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    return Statevector(qc)

def test_stateprep_from_label_basic_s0_1():
    sp = StatePreparation('01')
    assert sp.num_qubits == 2
    assert sp.name == 'state_preparation'
    assert sp.label == 'State Preparation'
    assert list(sp.params) == ['0', '1']

def test_stateprep_from_label_length_sets_num_qubits_s0_2():
    for label in ['0', '1', '01', '1010', '+-lr']:
        sp = StatePreparation(label)
        assert sp.num_qubits == len(label)

def test_stateprep_from_int_default_num_qubits_s0_3():
    sp = StatePreparation(1)
    assert sp.num_qubits == 1
    sp = StatePreparation(2)
    assert sp.num_qubits == 2
    sp = StatePreparation(7)
    assert sp.num_qubits == 3

def test_stateprep_from_int_explicit_num_qubits_s0_4():
    sp = StatePreparation(1, num_qubits=3)
    assert sp.num_qubits == 3
    assert sp.params == [1]

def test_stateprep_from_int_wraps_params_in_list_s0_5():
    sp = StatePreparation(5)
    assert isinstance(sp.params, list)
    assert sp.params == [5]

def test_stateprep_from_statevector_unwraps_data_s0_6():
    sv = Statevector([1, 0])
    sp = StatePreparation(sv)
    assert sp.num_qubits == 1
    assert not isinstance(sp.params, Statevector)
    np.testing.assert_allclose(np.asarray(sp.params), sv.data)

def test_stateprep_from_list_amplitudes_s0_7():
    amps = [1 / math.sqrt(2), 1 / math.sqrt(2)]
    sp = StatePreparation(amps)
    assert sp.num_qubits == 1
    np.testing.assert_allclose(np.asarray(sp.params), amps)

def test_stateprep_from_numpy_array_s0_8():
    amps = np.array([1, 0, 0, 0], dtype=complex)
    sp = StatePreparation(amps)
    assert sp.num_qubits == 2

def test_stateprep_num_qubits_with_non_int_raises_s0_9():
    with pytest.raises(QiskitError):
        StatePreparation('01', num_qubits=2)
    with pytest.raises(QiskitError):
        StatePreparation([1, 0], num_qubits=1)
    with pytest.raises(QiskitError):
        StatePreparation(Statevector([1, 0]), num_qubits=1)

def test_stateprep_num_qubits_with_int_allowed_s0_10():
    sp = StatePreparation(1, num_qubits=4)
    assert sp.num_qubits == 4

def test_stateprep_normalize_true_rescales_s0_11():
    amps = [2.0, 0.0]
    sp = StatePreparation(amps, normalize=True)
    np.testing.assert_allclose(np.asarray(sp.params), [1.0, 0.0])

def test_stateprep_normalize_true_arbitrary_scale_s0_12():
    amps = [3.0, 4.0]
    sp = StatePreparation(amps, normalize=True)
    norm = np.linalg.norm(np.asarray(sp.params))
    assert math.isclose(norm, 1.0, abs_tol=1e-12)

def test_stateprep_normalize_false_unnormalized_raises_s0_13():
    with pytest.raises(QiskitError):
        StatePreparation([2.0, 0.0])

def test_stateprep_normalize_false_normalized_ok_s0_14():
    sp = StatePreparation([1.0, 0.0])
    assert sp.num_qubits == 1

def test_stateprep_normalize_false_slightly_off_within_tol_s0_15():
    amps = [1.0 + 1e-12, 0.0]
    sp = StatePreparation(amps)
    assert sp.num_qubits == 1

def test_stateprep_normalize_false_outside_tol_raises_s0_16():
    amps = [1.0 + 1e-06, 0.0]
    with pytest.raises(QiskitError):
        StatePreparation(amps)

def test_stateprep_default_label_s0_17():
    sp = StatePreparation('0')
    assert sp.label == 'State Preparation'

def test_stateprep_default_label_inverse_s0_18():
    sp = StatePreparation('0', inverse=True)
    assert sp.label == 'State Preparation Dg'
    assert sp.name == 'state_preparation_dg'

def test_stateprep_custom_label_s0_19():
    sp = StatePreparation('0', label='MyPrep')
    assert sp.label == 'MyPrep'

def test_stateprep_custom_label_inverse_s0_20():
    sp = StatePreparation('0', label='MyPrep', inverse=True)
    assert sp.label == 'MyPrep Dg'

def test_get_num_qubits_str_s0_21():
    sp = StatePreparation('0101')
    assert sp.num_qubits == 4

def test_get_num_qubits_int_no_num_qubits_s0_22():
    assert StatePreparation(1).num_qubits == 1
    assert StatePreparation(2).num_qubits == 2
    assert StatePreparation(3).num_qubits == 2
    assert StatePreparation(4).num_qubits == 3
    assert StatePreparation(8).num_qubits == 4

def test_get_num_qubits_array_power_of_two_s0_23():
    assert StatePreparation([1, 0]).num_qubits == 1
    assert StatePreparation([1, 0, 0, 0]).num_qubits == 2
    assert StatePreparation([1, 0, 0, 0, 0, 0, 0, 0]).num_qubits == 3

def test_get_num_qubits_array_not_power_of_two_raises_s0_24():
    with pytest.raises(QiskitError):
        StatePreparation([1, 0, 0])

def test_get_num_qubits_array_length_one_raises_s0_25():
    with pytest.raises(QiskitError):
        StatePreparation([1])

def test_get_num_qubits_array_length_two_ok_s0_26():
    sp = StatePreparation([1, 0])
    assert sp.num_qubits == 1

def test_define_from_label_bit_one_s0_27():
    sp = StatePreparation('1')
    sv = _statevector_of(sp)
    np.testing.assert_allclose(sv.data, [0, 1], atol=1e-12)

def test_define_from_label_bit_zero_s0_28():
    sp = StatePreparation('0')
    sv = _statevector_of(sp)
    np.testing.assert_allclose(sv.data, [1, 0], atol=1e-12)

def test_define_from_label_plus_s0_29():
    sp = StatePreparation('+')
    sv = _statevector_of(sp)
    np.testing.assert_allclose(sv.data, [1 / math.sqrt(2), 1 / math.sqrt(2)], atol=1e-12)

def test_define_from_label_minus_s0_30():
    sp = StatePreparation('-')
    sv = _statevector_of(sp)
    np.testing.assert_allclose(sv.data, [1 / math.sqrt(2), -1 / math.sqrt(2)], atol=1e-12)

def test_define_from_label_r_s0_31():
    sp = StatePreparation('r')
    sv = _statevector_of(sp)
    np.testing.assert_allclose(sv.data, [1 / math.sqrt(2), 1j / math.sqrt(2)], atol=1e-12)

def test_define_from_label_l_s0_32():
    sp = StatePreparation('l')
    sv = _statevector_of(sp)
    np.testing.assert_allclose(sv.data, [1 / math.sqrt(2), -1j / math.sqrt(2)], atol=1e-12)

def test_define_from_label_multi_qubit_s0_33():
    sp = StatePreparation('10')
    sv = _statevector_of(sp)
    expected = np.zeros(4, dtype=complex)
    expected[2] = 1.0
    np.testing.assert_allclose(sv.data, expected, atol=1e-12)

def test_define_from_label_inverse_s0_34():
    sp = StatePreparation('+', inverse=True)
    sv = _statevector_of(sp)
    np.testing.assert_allclose(sv.data, [1 / math.sqrt(2), 1 / math.sqrt(2)], atol=1e-12)

def test_define_from_int_one_s0_35():
    sp = StatePreparation(1)
    sv = _statevector_of(sp)
    np.testing.assert_allclose(sv.data, [0, 1], atol=1e-12)

def test_define_from_int_two_s0_36():
    sp = StatePreparation(2)
    sv = _statevector_of(sp)
    expected = np.zeros(4, dtype=complex)
    expected[2] = 1.0
    np.testing.assert_allclose(sv.data, expected, atol=1e-12)

def test_define_from_int_three_s0_37():
    sp = StatePreparation(3)
    sv = _statevector_of(sp)
    expected = np.zeros(4, dtype=complex)
    expected[3] = 1.0
    np.testing.assert_allclose(sv.data, expected, atol=1e-12)

def test_define_from_int_exceeds_num_qubits_raises_s0_38():
    with pytest.raises(QiskitError):
        sp = StatePreparation(8, num_qubits=2)
        sp.definition

def test_define_from_int_exact_num_qubits_ok_s0_39():
    sp = StatePreparation(3, num_qubits=2)
    sv = _statevector_of(sp)
    expected = np.zeros(4, dtype=complex)
    expected[3] = 1.0
    np.testing.assert_allclose(sv.data, expected, atol=1e-12)

def test_define_synthesis_isom_basic_s0_40():
    amps = [1 / math.sqrt(2), 1 / math.sqrt(2)]
    sp = StatePreparation(amps)
    sv = _statevector_of(sp)
    np.testing.assert_allclose(sv.data, amps, atol=1e-12)

def test_define_synthesis_isom_inverse_s0_41():
    amps = [1 / math.sqrt(2), 1j / math.sqrt(2)]
    sp = StatePreparation(amps, inverse=True)
    sv = _statevector_of(sp)
    expected = np.conj(amps)
    np.testing.assert_allclose(sv.data, expected, atol=1e-12)

def test_define_synthesis_isom_two_qubits_s0_42():
    amps = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    sp = StatePreparation(amps)
    sv = _statevector_of(sp)
    np.testing.assert_allclose(sv.data, amps, atol=1e-12)

def test_inverse_returns_new_instance_s0_43():
    sp = StatePreparation('0')
    inv = sp.inverse()
    assert isinstance(inv, StatePreparation)
    assert inv is not sp

def test_inverse_flips_inverse_flag_s0_44():
    sp = StatePreparation('0')
    inv = sp.inverse()
    assert inv._inverse is True
    inv2 = inv.inverse()
    assert inv2._inverse is False

def test_inverse_preserves_params_arg_s0_45():
    sp = StatePreparation('01')
    inv = sp.inverse()
    assert inv._params_arg == '01'

def test_inverse_preserves_params_arg_int_s0_46():
    sp = StatePreparation(3)
    inv = sp.inverse()
    assert inv._params_arg == 3

def test_inverse_passes_num_qubits_only_when_from_int_s0_47():
    sp = StatePreparation(3)
    inv = sp.inverse()
    assert inv.num_qubits == sp.num_qubits
    sp2 = StatePreparation('01')
    inv2 = sp2.inverse()
    assert inv2.num_qubits == sp2.num_qubits

def test_inverse_default_label_becomes_none_s0_48():
    sp = StatePreparation('0')
    inv = sp.inverse()
    assert inv.label == 'State Preparation Dg'

def test_inverse_custom_label_preserved_s0_49():
    sp = StatePreparation('0', label='Custom')
    inv = sp.inverse()
    assert inv.label == 'Custom Dg'

def test_inverse_annotated_kwarg_accepted_s0_50():
    sp = StatePreparation('0')
    inv = sp.inverse(annotated=True)
    assert isinstance(inv, StatePreparation)

def test_broadcast_arguments_correct_count_s0_51():
    sp = StatePreparation('01')
    q = QuantumRegister(2, 'q')
    result = list(sp.broadcast_arguments([q[:]], []))
    assert len(result) == 1
    flat_qargs, cargs = result[0]
    assert len(flat_qargs) == 2
    assert cargs == []

def test_broadcast_arguments_wrong_count_raises_s0_52():
    sp = StatePreparation('01')
    q = QuantumRegister(3, 'q')
    with pytest.raises(QiskitError):
        list(sp.broadcast_arguments([q[:]], []))

def test_broadcast_arguments_too_few_raises_s0_53():
    sp = StatePreparation('01')
    q = QuantumRegister(1, 'q')
    with pytest.raises(QiskitError):
        list(sp.broadcast_arguments([q[:]], []))

def test_validate_parameter_valid_strings_s0_54():
    sp = StatePreparation('0')
    for s in ['0', '1', '+', '-', 'l', 'r']:
        assert sp.validate_parameter(s) == s

def test_validate_parameter_invalid_string_raises_s0_55():
    sp = StatePreparation('0')
    with pytest.raises(CircuitError):
        sp.validate_parameter('x')

def test_validate_parameter_int_s0_56():
    sp = StatePreparation('0')
    assert sp.validate_parameter(5) == complex(5)

def test_validate_parameter_float_s0_57():
    sp = StatePreparation('0')
    assert sp.validate_parameter(1.5) == complex(1.5)

def test_validate_parameter_complex_s0_58():
    sp = StatePreparation('0')
    assert sp.validate_parameter(1 + 2j) == complex(1 + 2j)

def test_validate_parameter_numpy_number_s0_59():
    sp = StatePreparation('0')
    result = sp.validate_parameter(np.float64(2.5))
    assert result == complex(2.5)
    assert isinstance(result, complex)

def test_validate_parameter_numpy_int_s0_60():
    sp = StatePreparation('0')
    result = sp.validate_parameter(np.int64(3))
    assert result == complex(3)

def test_validate_parameter_invalid_type_raises_s0_61():
    sp = StatePreparation('0')
    with pytest.raises(CircuitError):
        sp.validate_parameter([1, 2])

def test_validate_parameter_none_raises_s0_62():
    sp = StatePreparation('0')
    with pytest.raises(CircuitError):
        sp.validate_parameter(None)

def test_return_repeat_returns_gate_s0_63():
    sp = StatePreparation('01')
    rep = sp._return_repeat(3)
    assert isinstance(rep, Gate)
    assert rep.name == f'{sp.name}*3'
    assert rep.num_qubits == sp.num_qubits
    assert rep.params == []

def test_return_repeat_float_exponent_s0_64():
    sp = StatePreparation('0')
    rep = sp._return_repeat(0.5)
    assert rep.name == f'{sp.name}*0.5'

def test_usup_default_s0_65():
    g = UniformSuperpositionGate()
    assert g.name == 'USup'
    assert g.num_qubits == 1
    assert g.params == [2]

def test_usup_num_qubits_none_ceil_log2_s0_66():
    assert UniformSuperpositionGate(2).num_qubits == 1
    assert UniformSuperpositionGate(3).num_qubits == 2
    assert UniformSuperpositionGate(4).num_qubits == 2
    assert UniformSuperpositionGate(5).num_qubits == 3
    assert UniformSuperpositionGate(8).num_qubits == 3
    assert UniformSuperpositionGate(9).num_qubits == 4

def test_usup_explicit_num_qubits_s0_67():
    g = UniformSuperpositionGate(3, num_qubits=3)
    assert g.num_qubits == 3

def test_usup_explicit_num_qubits_exact_s0_68():
    g = UniformSuperpositionGate(4, num_qubits=2)
    assert g.num_qubits == 2

def test_usup_num_superpos_states_le_one_raises_s0_69():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(1)
    with pytest.raises(ValueError):
        UniformSuperpositionGate(0)
    with pytest.raises(ValueError):
        UniformSuperpositionGate(-1)

def test_usup_num_qubits_too_small_raises_s0_70():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(5, num_qubits=1)

def test_usup_num_qubits_non_int_raises_s0_71():
    with pytest.raises(ValueError):
        UniformSuperpositionGate(3, num_qubits=2.0)

def test_usup_params_contains_num_superpos_states_s0_72():
    g = UniformSuperpositionGate(7)
    assert g.params == [7]

def test_usup_define_power_of_two_s0_73():
    g = UniformSuperpositionGate(4)
    sv = _statevector_of(g)
    expected = np.ones(4, dtype=complex) / 2.0
    np.testing.assert_allclose(sv.data, expected, atol=1e-12)

def test_usup_define_power_of_two_two_qubits_s0_74():
    g = UniformSuperpositionGate(2)
    sv = _statevector_of(g)
    expected = np.ones(2, dtype=complex) / math.sqrt(2)
    np.testing.assert_allclose(sv.data, expected, atol=1e-12)

def test_usup_define_non_power_of_two_three_s0_75():
    g = UniformSuperpositionGate(3)
    sv = _statevector_of(g)
    expected = np.zeros(4, dtype=complex)
    expected[:3] = 1 / math.sqrt(3)
    np.testing.assert_allclose(sv.data, expected, atol=1e-12)

def test_usup_define_non_power_of_two_five_s0_76():
    g = UniformSuperpositionGate(5)
    sv = _statevector_of(g)
    expected = np.zeros(8, dtype=complex)
    expected[:5] = 1 / math.sqrt(5)
    np.testing.assert_allclose(sv.data, expected, atol=1e-12)

def test_usup_define_non_power_of_two_six_s0_77():
    g = UniformSuperpositionGate(6)
    sv = _statevector_of(g)
    expected = np.zeros(8, dtype=complex)
    expected[:6] = 1 / math.sqrt(6)
    np.testing.assert_allclose(sv.data, expected, atol=1e-12)

def test_usup_define_non_power_of_two_seven_s0_78():
    g = UniformSuperpositionGate(7)
    sv = _statevector_of(g)
    expected = np.zeros(8, dtype=complex)
    expected[:7] = 1 / math.sqrt(7)
    np.testing.assert_allclose(sv.data, expected, atol=1e-12)

def test_usup_define_extra_qubits_s0_79():
    g = UniformSuperpositionGate(3, num_qubits=3)
    sv = _statevector_of(g)
    expected = np.zeros(8, dtype=complex)
    expected[:3] = 1 / math.sqrt(3)
    np.testing.assert_allclose(sv.data, expected, atol=1e-12)

def test_usup_define_definition_is_circuit_s0_80():
    g = UniformSuperpositionGate(3)
    assert isinstance(g.definition, QuantumCircuit)
    assert g.definition.num_qubits == g.num_qubits

def test_usup_define_power_of_two_definition_is_circuit_s0_81():
    g = UniformSuperpositionGate(4)
    assert isinstance(g.definition, QuantumCircuit)
    assert g.definition.num_qubits == g.num_qubits

def test_stateprep_definition_num_qubits_matches_s0_82():
    for params in ['01', 3, [1, 0, 0, 0]]:
        sp = StatePreparation(params)
        assert sp.definition.num_qubits == sp.num_qubits

def test_stateprep_inverse_roundtrip_statevector_s0_83():
    amps = [1 / math.sqrt(2), 1j / math.sqrt(2)]
    sp = StatePreparation(amps)
    inv = sp.inverse()
    sv = _statevector_of(sp)
    sv_inv = _statevector_of(inv)
    np.testing.assert_allclose(sv_inv.data, np.conj(sv.data), atol=1e-12)

def test_stateprep_label_inverse_roundtrip_s0_84():
    sp = StatePreparation('+-')
    inv = sp.inverse()
    inv2 = inv.inverse()
    assert inv2._inverse is False
    assert inv2.label == 'State Preparation'

def test_stateprep_int_inverse_roundtrip_s0_85():
    sp = StatePreparation(5)
    inv = sp.inverse()
    inv2 = inv.inverse()
    assert inv2._inverse is False
    assert inv2.num_qubits == sp.num_qubits

def test_stateprep_operator_unitary_for_label_s0_86():
    sp = StatePreparation('+')
    op = Operator(sp)
    expected = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    np.testing.assert_allclose(op.data, expected, atol=1e-12)

def test_usup_operator_unitary_power_of_two_s0_87():
    g = UniformSuperpositionGate(2)
    op = Operator(g)
    expected = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
    np.testing.assert_allclose(op.data, expected, atol=1e-12)
