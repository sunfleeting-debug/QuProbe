# === Segment 0 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford, Pauli, SparsePauliOp
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError

def _zero_state(nq):
    """Return a StabilizerState representing |0…0⟩ via a Clifford circuit."""
    circ = QuantumCircuit(nq)
    return StabilizerState(circ)

def _plus_state(nq):
    """Return a StabilizerState representing |+…+⟩ via a Clifford circuit."""
    circ = QuantumCircuit(nq)
    for i in range(nq):
        circ.h(i)
    return StabilizerState(circ)

def _bell_state():
    """Return the 2-qubit Bell state (|00⟩+|11⟩)/√2."""
    circ = QuantumCircuit(2)
    circ.h(0)
    circ.cx(0, 1)
    return StabilizerState(circ)

def test_init_from_stabilizer_state_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1():
    s = _zero_state(2)
    s2 = StabilizerState(s)
    assert s2.num_qubits == 2
    assert s == s2

def test_init_from_clifford_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2():
    circ = QuantumCircuit(2)
    circ.h(0)
    circ.cx(0, 1)
    cliff = Clifford(circ)
    s = StabilizerState(cliff)
    assert s.num_qubits == 2

def test_init_from_pauli_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3():
    p = Pauli('XZ')
    s = StabilizerState(p)
    assert s.num_qubits == 2

def test_init_from_quantum_circuit_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    s = StabilizerState(circ)
    assert s.num_qubits == 3

def test_eq_same_state_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5():
    s1 = _zero_state(2)
    s2 = _zero_state(2)
    assert s1 == s2

def test_eq_different_state_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6():
    s1 = _zero_state(1)
    s2 = _plus_state(1)
    assert not s1 == s2

def test_repr_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7():
    s = _zero_state(1)
    r = repr(s)
    assert 'StabilizerState' in r

def test_clifford_property_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8():
    s = _zero_state(2)
    c = s.clifford
    assert isinstance(c, Clifford)
    assert c.num_qubits == 2

def test_num_qubits_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9():
    s = _zero_state(3)
    assert s.num_qubits == 3

def test_is_valid_true_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10():
    s = _zero_state(2)
    assert s.is_valid() is True

def test_is_valid_bell_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11():
    s = _bell_state()
    assert s.is_valid() is True

def test_trace_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12():
    s = _zero_state(2)
    assert s.trace() == 1.0

def test_purity_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13():
    s = _zero_state(2)
    assert s.purity() == 1.0

def test_to_operator_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14():
    s = _zero_state(1)
    op = s.to_operator()
    assert op is not None
    mat = op.data
    assert mat.shape == (2, 2)

def test_conjugate_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15():
    s = _zero_state(2)
    c = s.conjugate()
    assert isinstance(c, StabilizerState)
    assert c.num_qubits == 2

def test_evolve_with_clifford_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16():
    s = _zero_state(1)
    circ = QuantumCircuit(1)
    circ.h(0)
    evolved = s.evolve(circ)
    assert isinstance(evolved, StabilizerState)
    assert evolved.num_qubits == 1

def test_evolve_with_stabilizer_state_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17():
    s1 = _zero_state(1)
    s2 = _zero_state(1)
    evolved = s1.evolve(s2)
    assert isinstance(evolved, StabilizerState)

def test_expectation_value_zz_on_zero_state_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18():
    s = _zero_state(2)
    p = Pauli('ZZ')
    val = s.expectation_value(p)
    assert val == 1

def test_expectation_value_xx_on_zero_state_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19():
    s = _zero_state(2)
    p = Pauli('XX')
    val = s.expectation_value(p)
    assert val == 0

def test_expectation_value_x_on_plus_state_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20():
    s = _plus_state(1)
    p = Pauli('X')
    val = s.expectation_value(p)
    assert val == 1

def test_expectation_value_z_on_plus_state_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21():
    s = _plus_state(1)
    p = Pauli('Z')
    val = s.expectation_value(p)
    assert val == 0

def test_expectation_value_sparse_pauli_op_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22():
    s = _zero_state(1)
    op = SparsePauliOp(['Z', 'X'], coeffs=[1.0, 0.5])
    val = s.expectation_value(op)
    assert val == 1.0

def test_expectation_value_invalid_operator_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23():
    s = _zero_state(1)
    with pytest.raises(QiskitError):
        s.expectation_value('not_an_operator')

def test_expectation_value_with_qargs_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24():
    s = _zero_state(2)
    p = Pauli('Z')
    val = s.expectation_value(p, qargs=[1])
    assert val == 1

def test_equiv_same_state_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25():
    s1 = _zero_state(2)
    s2 = _zero_state(2)
    assert s1.equiv(s2) is True

def test_equiv_different_state_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26():
    s1 = _zero_state(1)
    s2 = _plus_state(1)
    assert s1.equiv(s2) is False

def test_equiv_different_num_qubits_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27():
    s1 = _zero_state(1)
    s2 = _zero_state(2)
    assert s1.equiv(s2) is False

def test_equiv_with_circuit_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28():
    s1 = _zero_state(1)
    circ = QuantumCircuit(1)
    assert s1.equiv(circ) is True

def test_equiv_with_invalid_input_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29():
    s1 = _zero_state(1)
    assert s1.equiv('bad_input') is False

def test_probabilities_zero_state_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30():
    s = _zero_state(2)
    probs = s.probabilities()
    assert len(probs) == 4
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
    assert probs[2] == pytest.approx(0.0)
    assert probs[3] == pytest.approx(0.0)

def test_probabilities_plus_state_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31():
    s = _plus_state(1)
    probs = s.probabilities()
    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(0.5)

def test_probabilities_bell_state_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32():
    s = _bell_state()
    probs = s.probabilities()
    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(0.0)
    assert probs[2] == pytest.approx(0.0)
    assert probs[3] == pytest.approx(0.5)

def test_probabilities_with_qargs_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33():
    s = _zero_state(2)
    probs = s.probabilities(qargs=[0])
    assert len(probs) == 2
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)

def test_probabilities_dict_zero_state_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34():
    s = _zero_state(2)
    d = s.probabilities_dict()
    assert '00' in d
    assert d['00'] == pytest.approx(1.0)

def test_probabilities_dict_with_decimals_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35():
    s = _plus_state(1)
    d = s.probabilities_dict(decimals=2)
    for v in d.values():
        assert v == round(v, 2)

def test_probabilities_dict_from_bitstring_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36():
    s = _zero_state(2)
    d = s.probabilities_dict_from_bitstring('00')
    assert '00' in d
    assert d['00'] == pytest.approx(1.0)

def test_probabilities_dict_from_bitstring_wrong_outcome_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37():
    s = _zero_state(1)
    d = s.probabilities_dict_from_bitstring('1')
    assert d.get('1', 0) == pytest.approx(0.0)

def test_reset_all_qubits_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38():
    s = _plus_state(2)
    r = s.reset()
    assert isinstance(r, StabilizerState)
    assert r.num_qubits == 2
    probs = r.probabilities()
    assert probs[0] == pytest.approx(1.0)

def test_reset_single_qubit_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39():
    s = _plus_state(2)
    r = s.reset(qargs=[0])
    assert isinstance(r, StabilizerState)
    assert r.num_qubits == 2

def test_measure_all_qubits_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40():
    s = _zero_state(2)
    outcome, post = s.measure()
    assert isinstance(outcome, str)
    assert len(outcome) == 2
    assert isinstance(post, StabilizerState)

def test_measure_single_qubit_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41():
    s = _zero_state(2)
    outcome, post = s.measure(qargs=[0])
    assert isinstance(outcome, str)
    assert len(outcome) == 1
    assert isinstance(post, StabilizerState)

def test_measure_deterministic_zero_state_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42():
    s = _zero_state(1)
    outcome, post = s.measure()
    assert outcome == '0'

def test_sample_memory_shape_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43():
    s = _zero_state(2)
    mem = s.sample_memory(shots=10)
    assert len(mem) == 10
    for outcome in mem:
        assert isinstance(outcome, str)
        assert len(outcome) == 2

def test_sample_memory_deterministic_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44():
    s = _zero_state(2)
    mem = s.sample_memory(shots=5)
    for outcome in mem:
        assert outcome == '00'

def test_sample_memory_with_qargs_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45():
    s = _zero_state(3)
    mem = s.sample_memory(shots=5, qargs=[0, 2])
    assert len(mem) == 5
    for outcome in mem:
        assert len(outcome) == 2

def test_add_not_implemented_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46():
    s = _zero_state(1)
    with pytest.raises(NotImplementedError):
        s + s

def test_multiply_not_implemented_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47():
    s = _zero_state(1)
    with pytest.raises(NotImplementedError):
        s * 2

def test_copy_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48():
    s = _zero_state(2)
    c = s.copy()
    assert isinstance(c, StabilizerState)
    assert c == s
    assert c is not s

def test_single_qubit_zero_state_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49():
    s = _zero_state(1)
    assert s.num_qubits == 1
    assert s.is_valid()
    assert s.trace() == 1.0
    assert s.purity() == 1.0

def test_bell_state_expectation_values_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50():
    s = _bell_state()
    assert s.expectation_value(Pauli('ZZ')) == 1
    assert s.expectation_value(Pauli('XX')) == 1
    assert s.expectation_value(Pauli('XI')) == 0
    assert s.expectation_value(Pauli('IX')) == 0

def test_probabilities_sum_to_one_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51():
    s = _bell_state()
    probs = s.probabilities()
    assert np.sum(probs) == pytest.approx(1.0)

def test_evolve_hadamard_on_zero_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52():
    s = _zero_state(1)
    circ = QuantumCircuit(1)
    circ.h(0)
    evolved = s.evolve(circ)
    probs = evolved.probabilities()
    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(0.5)

def test_conjugate_preserves_state_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53():
    s = _zero_state(2)
    c = s.conjugate()
    assert c == s

def test_probabilities_dict_from_bitstring_with_qargs_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54():
    s = _zero_state(2)
    d = s.probabilities_dict_from_bitstring('0', qargs=[0])
    assert '0' in d
    assert d['0'] == pytest.approx(1.0)

def test_reset_from_plus_state_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55():
    s = _plus_state(1)
    r = s.reset()
    probs = r.probabilities()
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford, Pauli, SparsePauliOp
from qiskit.circuit import QuantumCircuit

def _make_z_state(num_qubits=1):
    """Return a StabilizerState representing |0…0⟩."""
    qc = QuantumCircuit(num_qubits)
    return StabilizerState(qc)

def _make_x_state(num_qubits=1):
    """Return a StabilizerState representing |1…1⟩ (all X applied)."""
    qc = QuantumCircuit(num_qubits)
    for i in range(num_qubits):
        qc.x(i)
    return StabilizerState(qc)

def test_init_from_stabilizer_state_copy_s1_1_s0_56_s0_56_s0_56_s0_56_s0_56():
    """Constructing from another StabilizerState should share the same data."""
    s1 = _make_z_state(2)
    s2 = StabilizerState(s1)
    assert s1 == s2

def test_init_from_pauli_s1_2_s0_57_s0_57_s0_57_s0_57_s0_57():
    """Constructing from a Pauli object should succeed."""
    p = Pauli('XZ')
    s = StabilizerState(p)
    assert isinstance(s, StabilizerState)
    assert s.num_qubits == 2

def test_init_from_quantum_circuit_s1_3_s0_58_s0_58_s0_58_s0_58_s0_58():
    """Constructing from a QuantumCircuit should succeed."""
    qc = QuantumCircuit(3)
    qc.h(0)
    s = StabilizerState(qc)
    assert s.num_qubits == 3

def test_init_from_clifford_s1_4_s0_59_s0_59_s0_59_s0_59_s0_59():
    """Constructing from a Clifford object should succeed."""
    c = Clifford(QuantumCircuit(2))
    s = StabilizerState(c)
    assert s.num_qubits == 2

def test_init_validate_false_s1_5_s0_60_s0_60_s0_60_s0_60_s0_60():
    """Passing validate=False should still construct (no crash for valid input)."""
    c = Clifford(QuantumCircuit(1))
    s = StabilizerState(c, validate=False)
    assert s.num_qubits == 1

def test_from_stabilizer_list_basic_s1_6_s0_61_s0_61_s0_61_s0_61_s0_61():
    """Basic stabilizer list creation with commuting stabilizers."""
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    assert s.num_qubits == 2

def test_from_stabilizer_list_allow_redundant_s1_7_s0_62_s0_62_s0_62_s0_62_s0_62():
    """allow_redundant=True should accept redundant stabilizers."""
    s = StabilizerState.from_stabilizer_list(['+ZZI', '+IZI', '+IZZ'], allow_redundant=True)
    assert s.num_qubits == 3

def test_from_stabilizer_list_allow_underconstrained_s1_8_s0_63_s0_63_s0_63_s0_63_s0_63():
    """allow_underconstrained=True should accept fewer stabilizers."""
    s = StabilizerState.from_stabilizer_list(['+ZI'], allow_underconstrained=True)
    assert s.num_qubits == 2

def test_eq_same_state_s1_9_s0_64_s0_64_s0_64_s0_64_s0_64():
    s1 = _make_z_state(2)
    s2 = _make_z_state(2)
    assert s1 == s2

def test_eq_different_state_s1_10_s0_65_s0_65_s0_65_s0_65_s0_65():
    s1 = _make_z_state(1)
    s2 = _make_x_state(1)
    assert not s1 == s2

def test_repr_contains_class_name_s1_11_s0_66_s0_66_s0_66_s0_66_s0_66():
    s = _make_z_state(1)
    r = repr(s)
    assert 'StabilizerState' in r

def test_clifford_property_type_s1_12_s0_67_s0_67_s0_67_s0_67_s0_67():
    s = _make_z_state(2)
    assert isinstance(s.clifford, Clifford)

def test_is_valid_true_s1_13_s0_68_s0_68_s0_68_s0_68_s0_68():
    s = _make_z_state(2)
    assert s.is_valid() is True

def test_add_raises_s1_14_s0_69_s0_69_s0_69_s0_69_s0_69():
    s = _make_z_state(1)
    with pytest.raises(NotImplementedError, match='does not support addition'):
        s + s

def test_multiply_raises_s1_15_s0_70_s0_70_s0_70_s0_70_s0_70():
    s = _make_z_state(1)
    with pytest.raises(NotImplementedError, match='does not support scalar multiplication'):
        s._multiply(2)

def test_trace_valid_state_s1_16_s0_71_s0_71_s0_71_s0_71_s0_71():
    s = _make_z_state(2)
    assert s.trace() == 1.0

def test_purity_valid_state_s1_17_s0_72_s0_72_s0_72_s0_72_s0_72():
    s = _make_z_state(2)
    assert s.purity() == 1.0

def test_to_operator_returns_operator_s1_18_s0_73_s0_73_s0_73_s0_73_s0_73():
    from qiskit.quantum_info.operators.operator import Operator
    s = _make_z_state(1)
    op = s.to_operator()
    assert isinstance(op, Operator)

def test_conjugate_returns_stabilizer_state_s1_19_s0_74_s0_74_s0_74_s0_74_s0_74():
    s = _make_z_state(2)
    c = s.conjugate()
    assert isinstance(c, StabilizerState)

def test_evolve_with_clifford_s1_20_s0_75_s0_75_s0_75_s0_75_s0_75():
    s = _make_z_state(1)
    c = Clifford(QuantumCircuit(1))
    result = s.evolve(c)
    assert isinstance(result, StabilizerState)

def test_evolve_with_quantum_circuit_s1_21_s0_76_s0_76_s0_76_s0_76_s0_76():
    s = _make_z_state(1)
    qc = QuantumCircuit(1)
    qc.x(0)
    result = s.evolve(qc)
    assert isinstance(result, StabilizerState)

def test_evolve_with_stabilizer_state_s1_22_s0_77_s0_77_s0_77_s0_77_s0_77():
    s1 = _make_z_state(1)
    s2 = _make_x_state(1)
    result = s1.evolve(s2)
    assert isinstance(result, StabilizerState)

def test_expectation_value_pauli_identity_s1_23_s0_78_s0_78_s0_78_s0_78_s0_78():
    s = _make_z_state(2)
    p = Pauli('II')
    val = s.expectation_value(p)
    assert val == 1

def test_expectation_value_pauli_z_s1_24_s0_79_s0_79_s0_79_s0_79_s0_79():
    s = _make_z_state(1)
    p = Pauli('Z')
    val = s.expectation_value(p)
    assert val == 1

def test_expectation_value_pauli_x_on_z_state_s1_25_s0_80_s0_80_s0_80_s0_80_s0_80():
    s = _make_z_state(1)
    p = Pauli('X')
    val = s.expectation_value(p)
    assert val == 0

def test_expectation_value_sparse_pauli_op_s1_26_s0_81_s0_81_s0_81_s0_81_s0_81():
    s = _make_z_state(1)
    spo = SparsePauliOp(['Z'], coeffs=[1.0])
    val = s.expectation_value(spo)
    assert val == 1.0

def test_expectation_value_invalid_operator_raises_s1_27_s0_82_s0_82_s0_82_s0_82_s0_82():
    s = _make_z_state(1)
    with pytest.raises(QiskitError, match='not a Pauli or SparsePauliOp'):
        s.expectation_value('not_an_operator')

def test_expectation_value_pauli_with_qargs_s1_28_s0_83_s0_83_s0_83_s0_83_s0_83():
    s = _make_z_state(2)
    p = Pauli('Z')
    val = s.expectation_value(p, qargs=[0])
    assert val == 1

def test_expectation_value_pauli_internal_raises_s1_29_s0_84_s0_84_s0_84_s0_84_s0_84():
    s = _make_z_state(1)
    with pytest.raises(QiskitError, match='not a Pauli operator'):
        s._expectation_value_pauli('not_a_pauli')

def test_equiv_same_state_s1_30_s0_85_s0_85_s0_85_s0_85_s0_85():
    s1 = _make_z_state(2)
    s2 = _make_z_state(2)
    assert s1.equiv(s2) is True

def test_equiv_different_state_s1_31_s0_86_s0_86_s0_86_s0_86_s0_86():
    s1 = _make_z_state(1)
    s2 = _make_x_state(1)
    assert s1.equiv(s2) is False

def test_equiv_different_num_qubits_s1_32_s0_87_s0_87_s0_87_s0_87_s0_87():
    s1 = _make_z_state(1)
    s2 = _make_z_state(2)
    assert s1.equiv(s2) is False

def test_equiv_with_clifford_s1_33_s0_88_s0_88_s0_88_s0_88_s0_88():
    s1 = _make_z_state(1)
    c = Clifford(QuantumCircuit(1))
    assert s1.equiv(c) is True

def test_equiv_with_invalid_input_s1_34_s0_89_s0_89_s0_89_s0_89_s0_89():
    s = _make_z_state(1)
    assert s.equiv('bad_input') is False

def test_probabilities_z_state_s1_35_s0_90_s0_90_s0_90_s0_90_s0_90():
    s = _make_z_state(1)
    probs = s.probabilities()
    assert len(probs) == 2
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)

def test_probabilities_with_qargs_s1_36_s0_91_s0_91_s0_91_s0_91_s0_91():
    s = _make_z_state(2)
    probs = s.probabilities(qargs=[0])
    assert len(probs) == 2

def test_probabilities_dict_z_state_s1_37_s0_92_s0_92_s0_92_s0_92_s0_92():
    s = _make_z_state(1)
    d = s.probabilities_dict()
    assert isinstance(d, dict)
    assert '0' in d
    assert d['0'] == pytest.approx(1.0)

def test_probabilities_dict_with_decimals_s1_38_s0_93_s0_93_s0_93_s0_93_s0_93():
    s = _make_z_state(2)
    d = s.probabilities_dict(decimals=2)
    for v in d.values():
        assert v == round(v, 2)

def test_probabilities_dict_from_bitstring_s1_39_s0_94_s0_94_s0_94_s0_94_s0_94():
    s = _make_z_state(1)
    d = s.probabilities_dict_from_bitstring('0')
    assert isinstance(d, dict)
    assert d.get('0', 0) == pytest.approx(1.0)

def test_probabilities_dict_from_bitstring_mismatch_s1_40_s0_95_s0_95_s0_95_s0_95_s0_95():
    s = _make_z_state(1)
    d = s.probabilities_dict_from_bitstring('1')
    assert d.get('1', 0) == pytest.approx(0.0)

def test_reset_all_qubits_s1_41_s0_96_s0_96_s0_96_s0_96_s0_96():
    s = _make_x_state(2)
    r = s.reset()
    assert isinstance(r, StabilizerState)
    probs = r.probabilities()
    assert probs[0] == pytest.approx(1.0)

def test_reset_specific_qubit_s1_42_s0_97_s0_97_s0_97_s0_97_s0_97():
    s = _make_x_state(2)
    r = s.reset(qargs=[0])
    assert isinstance(r, StabilizerState)

def test_measure_all_qubits_s1_43_s0_98_s0_98_s0_98_s0_98_s0_98():
    s = _make_z_state(2)
    outcome, post = s.measure()
    assert isinstance(outcome, str)
    assert len(outcome) == 2
    assert isinstance(post, StabilizerState)

def test_measure_specific_qubit_s1_44_s0_99_s0_99_s0_99_s0_99_s0_99():
    s = _make_z_state(2)
    outcome, post = s.measure(qargs=[0])
    assert len(outcome) == 1

def test_sample_memory_shape_s1_45_s0_100_s0_100_s0_100_s0_100_s0_100():
    s = _make_z_state(2)
    mem = s.sample_memory(shots=10)
    assert len(mem) == 10
    for m in mem:
        assert isinstance(m, str)
        assert len(m) == 2

def test_sample_memory_with_qargs_s1_46_s0_101_s0_101_s0_101_s0_101_s0_101():
    s = _make_z_state(3)
    mem = s.sample_memory(shots=5, qargs=[0, 2])
    assert len(mem) == 5
    for m in mem:
        assert len(m) == 2

def test_phase_exponent_identity_s1_47_s0_102_s0_102_s0_102_s0_102_s0_102():
    result = StabilizerState._phase_exponent(0, 0, 0, 0)
    assert result == 0

def test_rowsum_identity_s1_48_s0_103_s0_103_s0_103_s0_103_s0_103():
    p1 = Pauli('II')
    p2 = Pauli('II')
    result_pauli, result_phase = StabilizerState._rowsum(p1, 0, p2, 0)
    assert result_phase == 0

def test_rowsum_nondeterministic_runs_s1_49_s0_104_s0_104_s0_104_s0_104_s0_104():
    """Smoke test for _rowsum_nondeterministic."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    c = Clifford(qc)
    StabilizerState._rowsum_nondeterministic(c, 0, 1)

def test_rowsum_deterministic_runs_s1_50_s0_105_s0_105_s0_105_s0_105_s0_105():
    """Smoke test for _rowsum_deterministic."""
    qc = QuantumCircuit(2)
    qc.h(0)
    c = Clifford(qc)
    aux = Pauli(2 * 'I')
    result = StabilizerState._rowsum_deterministic(c, aux, 0)
    assert isinstance(result, Pauli)

def test_measure_and_update_deterministic_s1_51_s0_106_s0_106_s0_106_s0_106_s0_106():
    """Measuring a qubit in a computational basis state should be deterministic."""
    s = _make_z_state(1)
    outcome = s._measure_and_update(0, 0)
    assert outcome == 0

def test_measure_and_update_random_s1_52_s0_107_s0_107_s0_107_s0_107_s0_107():
    """Measuring a qubit in superposition should return 0 or 1."""
    qc = QuantumCircuit(1)
    qc.h(0)
    s = StabilizerState(qc)
    outcome = s._measure_and_update(0, 1)
    assert outcome in (0, 1)

def test_probabilities_bell_state_s1_53_s0_108_s0_108_s0_108_s0_108_s0_108():
    """Bell state |Φ+⟩ should give 50/50 probabilities."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    probs = s.probabilities()
    assert probs[0] == pytest.approx(0.5, abs=1e-07)
    assert probs[3] == pytest.approx(0.5, abs=1e-07)
    assert probs[1] == pytest.approx(0.0, abs=1e-07)
    assert probs[2] == pytest.approx(0.0, abs=1e-07)

def test_probabilities_dict_bell_state_s1_54_s0_109_s0_109_s0_109_s0_109_s0_109():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    d = s.probabilities_dict()
    assert '00' in d
    assert '11' in d
    assert d['00'] == pytest.approx(0.5, abs=1e-07)
    assert d['11'] == pytest.approx(0.5, abs=1e-07)

def test_expectation_value_sparse_pauli_multi_term_s1_55_s0_110_s0_110_s0_110_s0_110_s0_110():
    s = _make_z_state(1)
    spo = SparsePauliOp(['Z', 'X'], coeffs=[1.0, 1.0])
    val = s.expectation_value(spo)
    assert val == pytest.approx(1.0)

def test_reset_none_returns_zero_state_s1_56_s0_111_s0_111_s0_111_s0_111_s0_111():
    s = _make_x_state(3)
    r = s.reset()
    probs = r.probabilities()
    assert probs[0] == pytest.approx(1.0)
    for i in range(1, 8):
        assert probs[i] == pytest.approx(0.0)

def test_sample_memory_deterministic_s1_57_s0_112_s0_112_s0_112_s0_112_s0_112():
    """All shots on |00⟩ should give '00'."""
    s = _make_z_state(2)
    mem = s.sample_memory(shots=20)
    assert all((m == '00' for m in mem))

def test_equiv_different_clifford_s1_58_s0_113_s0_113_s0_113_s0_113_s0_113():
    s1 = _make_z_state(1)
    qc = QuantumCircuit(1)
    qc.x(0)
    c = Clifford(qc)
    assert s1.equiv(c) is False

def test_probabilities_dict_from_bitstring_with_qargs_s1_59_s0_114_s0_114_s0_114_s0_114_s0_114():
    s = _make_z_state(2)
    d = s.probabilities_dict_from_bitstring('0', qargs=[0])
    assert isinstance(d, dict)

def test_probabilities_dict_decimals_rounding_s1_60_s0_115_s0_115_s0_115_s0_115_s0_115():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    d = s.probabilities_dict(decimals=1)
    for v in d.values():
        assert v == round(v, 1)
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState

def test_reset_partial_qubit_deterministic_s1_1_s0_116_s0_116_s0_116_s0_116():
    """Resetting a qubit known to be in |1> should yield |0> after reset."""
    qc = QuantumCircuit(2)
    qc.x(0)
    s = StabilizerState(qc)
    r = s.reset([0])
    probs = r.probabilities()
    assert probs[0] == pytest.approx(1.0, abs=1e-07)
    for i in range(1, 4):
        assert probs[i] == pytest.approx(0.0, abs=1e-07)
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState

def test_probabilities_dict_from_bitstring_decimals_not_incremented_s1_1_s0_117_s0_117_s0_117():
    """Verify that probabilities_dict_from_bitstring does not alter the decimals parameter."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    d = s.probabilities_dict_from_bitstring('00', decimals=0)
    for v in d.values():
        assert v == round(v, 0), f'Value {v} is not rounded to 0 decimal places'
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState
from qiskit.exceptions import QiskitError

def test_expectation_value_invalid_operator_error_message_contains_full_type_s1_1_s0_118_s0_118():
    """The error message for an invalid operator should contain the full type repr,
    e.g. <class 'int'>, not just the class name."""
    s = StabilizerState(QuantumCircuit(1))
    with pytest.raises(QiskitError, match="<class 'int'>"):
        s.expectation_value(42)

def test_expectation_value_invalid_operator_error_message_not_just_name_s1_2_s0_119_s0_119():
    """Ensure the error message uses type(oper) not type(oper).__name__."""
    s = StabilizerState(QuantumCircuit(1))
    with pytest.raises(QiskitError) as exc_info:
        s.expectation_value('not_an_operator')
    msg = str(exc_info.value)
    assert "<class 'str'>" in msg
import pytest
import numpy as np
from unittest.mock import patch
from collections import defaultdict
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState

def test_probabilities_no_double_count_with_defaultdict_s1_1_s0_120():
    """Ensure probabilities() does not double-count when probabilities_dict
    returns a defaultdict whose __missing__ triggers during iteration."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    real_dict = s.probabilities_dict()
    dd = defaultdict(float)
    for k, v in real_dict.items():
        dd[k] = v
    dd.clear()

    class TriggerDefaultDict(defaultdict):

        def __init__(self, mapping):
            super().__init__(float)
            self._data = dict(mapping)
            self._keys = list(mapping.keys())
            self._idx = 0

        def __getitem__(self, key):
            if key not in self._data:
                self._data[key] = 0.0
            return self._data[key]

        def __setitem__(self, key, value):
            self._data[key] = value

        def items(self):
            keys = list(self._data.keys())
            for k in keys:
                yield (k, self._data[k])

    class SneakyDict(dict):

        def __init__(self, data):
            super().__init__(data)
            self._access_count = {}

        def __getitem__(self, key):
            self._access_count[key] = self._access_count.get(key, 0) + 1
            return super().__getitem__(key)

        def items(self):
            for k, v in super().items():
                yield (k, v)
                yield (k, v)
    data = {'00': 0.25, '01': 0.25, '10': 0.25, '11': 0.25}
    sneaky = SneakyDict(data)
    with patch.object(s, 'probabilities_dict', return_value=sneaky):
        probs = s.probabilities()
    assert probs.sum() == pytest.approx(1.0, abs=1e-10), f'Probabilities sum to {probs.sum()}, expected 1.0'

# === Segment 1 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState

def test_tensor_product_order_s1_1():
    """Test that tensor product preserves operand order: self ⊗ other."""
    qc_self = QuantumCircuit(1)
    s_self = StabilizerState(qc_self)
    qc_other = QuantumCircuit(1)
    qc_other.x(0)
    s_other = StabilizerState(qc_other)
    result = s_self.tensor(s_other)
    probs = result.probabilities_dict()
    assert '01' in probs
    assert probs['01'] == pytest.approx(1.0, abs=1e-10)
    assert probs.get('10', 0.0) == pytest.approx(0.0, abs=1e-10)
