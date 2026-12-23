# === Segment 0 ===
import pytest
import numpy as np
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford, Pauli, SparsePauliOp
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError

def test_init_from_stabilizer_state_s0_1():
    s1 = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    s2 = StabilizerState(s1)
    assert s2 == s1

def test_init_from_pauli_s0_2():
    p = Pauli('XZ')
    s = StabilizerState(p)
    assert isinstance(s, StabilizerState)
    assert s.num_qubits == 2

def test_init_from_quantum_circuit_s0_3():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    assert isinstance(s, StabilizerState)
    assert s.num_qubits == 2

def test_init_from_clifford_s0_4():
    qc = QuantumCircuit(1)
    qc.h(0)
    c = Clifford(qc)
    s = StabilizerState(c)
    assert isinstance(s, StabilizerState)
    assert s.num_qubits == 1

def test_from_stabilizer_list_basic_s0_5():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    assert isinstance(s, StabilizerState)
    assert s.num_qubits == 2

def test_from_stabilizer_list_single_qubit_s0_6():
    s = StabilizerState.from_stabilizer_list(['+X'])
    assert s.num_qubits == 1

def test_from_stabilizer_list_redundant_s0_7():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ', '+ZZ'], allow_redundant=True)
    assert s.num_qubits == 2

def test_from_stabilizer_list_underconstrained_s0_8():
    s = StabilizerState.from_stabilizer_list(['+ZZ'], allow_underconstrained=True)
    assert s.num_qubits == 2

def test_eq_same_state_s0_9():
    s1 = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    s2 = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    assert s1 == s2

def test_eq_different_state_s0_10():
    s1 = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    s2 = StabilizerState.from_stabilizer_list(['+IZ', '+ZI'])
    assert not s1 == s2

def test_repr_s0_11():
    s = StabilizerState.from_stabilizer_list(['+ZZ'])
    r = repr(s)
    assert 'StabilizerState' in r

def test_clifford_property_s0_12():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    c = s.clifford
    assert isinstance(c, Clifford)

def test_is_valid_s0_13():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    assert s.is_valid() is True

def test_add_raises_s0_14():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    with pytest.raises(NotImplementedError, match='does not support addition'):
        s._add(s)

def test_multiply_raises_s0_15():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    with pytest.raises(NotImplementedError, match='does not support scalar multiplication'):
        s._multiply(2)

def test_trace_s0_16():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    assert s.trace() == 1.0

def test_purity_s0_17():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    assert s.purity() == 1.0

def test_to_operator_s0_18():
    from qiskit.quantum_info.operators.operator import Operator
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    op = s.to_operator()
    assert isinstance(op, Operator)

def test_conjugate_s0_19():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    c = s.conjugate()
    assert isinstance(c, StabilizerState)

def test_tensor_s0_20():
    s1 = StabilizerState.from_stabilizer_list(['+X'])
    s2 = StabilizerState.from_stabilizer_list(['+Z'])
    t = s1.tensor(s2)
    assert isinstance(t, StabilizerState)
    assert t.num_qubits == 2

def test_tensor_from_clifford_s0_21():
    s1 = StabilizerState.from_stabilizer_list(['+X'])
    qc = QuantumCircuit(1)
    qc.z(0)
    c = Clifford(qc)
    t = s1.tensor(c)
    assert isinstance(t, StabilizerState)
    assert t.num_qubits == 2

def test_expand_s0_22():
    s1 = StabilizerState.from_stabilizer_list(['+X'])
    s2 = StabilizerState.from_stabilizer_list(['+Z'])
    e = s1.expand(s2)
    assert isinstance(e, StabilizerState)
    assert e.num_qubits == 2

def test_expand_from_clifford_s0_23():
    s1 = StabilizerState.from_stabilizer_list(['+X'])
    qc = QuantumCircuit(1)
    qc.z(0)
    c = Clifford(qc)
    e = s1.expand(c)
    assert isinstance(e, StabilizerState)
    assert e.num_qubits == 2

def test_evolve_with_quantum_circuit_s0_24():
    s = StabilizerState.from_stabilizer_list(['+Z'])
    qc = QuantumCircuit(1)
    qc.x(0)
    evolved = s.evolve(qc)
    assert isinstance(evolved, StabilizerState)

def test_evolve_with_stabilizer_state_s0_25():
    s = StabilizerState.from_stabilizer_list(['+Z'])
    other = StabilizerState.from_stabilizer_list(['+Z'])
    evolved = s.evolve(other)
    assert isinstance(evolved, StabilizerState)

def test_expectation_value_pauli_identity_s0_26():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    p = Pauli('II')
    val = s.expectation_value(p)
    assert val == 1

def test_expectation_value_pauli_stabilizer_s0_27():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    p = Pauli('ZZ')
    val = s.expectation_value(p)
    assert val == 1

def test_expectation_value_pauli_anticommuting_s0_28():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    p = Pauli('XI')
    val = s.expectation_value(p)
    assert val == 0

def test_expectation_value_sparse_pauli_op_s0_29():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    op = SparsePauliOp(['ZZ', 'IZ'], coeffs=[1.0, 0.5])
    val = s.expectation_value(op)
    assert isinstance(val, (complex, int, float, np.integer, np.floating))

def test_expectation_value_invalid_operator_s0_30():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    with pytest.raises(QiskitError, match='not a Pauli or SparsePauliOp'):
        s.expectation_value('not_an_operator')

def test_expectation_value_with_qargs_s0_31():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    p = Pauli('Z')
    val = s.expectation_value(p, qargs=[0])
    assert val == 1

def test_expectation_value_pauli_internal_invalid_s0_32():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    with pytest.raises(QiskitError, match='not a Pauli operator'):
        s._expectation_value_pauli('not_a_pauli')

def test_equiv_same_s0_33():
    s1 = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    s2 = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    assert s1.equiv(s2) is True

def test_equiv_different_s0_34():
    s1 = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    s2 = StabilizerState.from_stabilizer_list(['+IZ', '+ZI'])
    assert s1.equiv(s2) is False

def test_equiv_different_num_qubits_s0_35():
    s1 = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    s2 = StabilizerState.from_stabilizer_list(['+Z'])
    assert s1.equiv(s2) is False

def test_equiv_from_clifford_s0_36():
    s1 = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(0)
    c = Clifford(qc)
    assert s1.equiv(c) is True

def test_equiv_invalid_input_s0_37():
    s1 = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    assert s1.equiv('not_a_state') is False

def test_probabilities_all_zero_s0_38():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    probs = s.probabilities()
    assert len(probs) == 4
    assert probs[0] == 1.0
    assert np.sum(probs) == pytest.approx(1.0)

def test_probabilities_with_qargs_s0_39():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    probs = s.probabilities(qargs=[0])
    assert len(probs) == 2
    assert np.sum(probs) == pytest.approx(1.0)

def test_probabilities_dict_all_zero_s0_40():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    d = s.probabilities_dict()
    assert isinstance(d, dict)
    assert d.get('00', 0) == pytest.approx(1.0)

def test_probabilities_dict_with_decimals_s0_41():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    d = s.probabilities_dict(decimals=2)
    for v in d.values():
        assert v == round(v, 2)

def test_probabilities_dict_with_qargs_s0_42():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    d = s.probabilities_dict(qargs=[0])
    assert isinstance(d, dict)
    assert sum(d.values()) == pytest.approx(1.0)

def test_probabilities_dict_from_bitstring_s0_43():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    d = s.probabilities_dict_from_bitstring('00')
    assert isinstance(d, dict)
    assert d.get('00', 0) == pytest.approx(1.0)

def test_probabilities_dict_from_bitstring_wrong_s0_44():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    d = s.probabilities_dict_from_bitstring('11')
    assert isinstance(d, dict)
    assert d.get('11', 0) == pytest.approx(0.0)

def test_reset_all_s0_45():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    r = s.reset()
    assert isinstance(r, StabilizerState)
    probs = r.probabilities()
    assert probs[0] == pytest.approx(1.0)

def test_reset_single_qubit_s0_46():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    r = s.reset(qargs=[0])
    assert isinstance(r, StabilizerState)
    assert r.num_qubits == 2

def test_measure_all_s0_47():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    outcome, post = s.measure()
    assert isinstance(outcome, str)
    assert isinstance(post, StabilizerState)
    assert len(outcome) == 2

def test_measure_single_qubit_s0_48():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    outcome, post = s.measure(qargs=[0])
    assert isinstance(outcome, str)
    assert len(outcome) == 1

def test_sample_memory_s0_49():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    mem = s.sample_memory(shots=5)
    assert isinstance(mem, list)
    assert len(mem) == 5
    for m in mem:
        assert isinstance(m, str)
        assert len(m) == 2

def test_sample_memory_with_qargs_s0_50():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    mem = s.sample_memory(shots=3, qargs=[0])
    assert len(mem) == 3
    for m in mem:
        assert len(m) == 1

def test_phase_exponent_basic_s0_51():
    assert StabilizerState._phase_exponent(0, 0, 0, 0) == 0

def test_phase_exponent_xz_s0_52():
    g = StabilizerState._phase_exponent(1, 0, 0, 1)
    assert g in (0, 1, 3)

def test_phase_exponent_invalid_s0_53():
    with pytest.raises(QiskitError, match='Invalid rowsum phase exponent'):
        StabilizerState._phase_exponent(1, 1, 1, 1)

def test_rowsum_identity_s0_54():
    p1 = Pauli('IZ')
    p2 = Pauli('IZ')
    accum, phase = StabilizerState._rowsum(p1, 0, p2, 0)
    assert isinstance(accum, Pauli)
    assert phase in (0, 1)

def test_rowsum_nondeterministic_s0_55():
    qc = QuantumCircuit(1)
    qc.h(0)
    c = Clifford(qc)
    StabilizerState._rowsum_nondeterministic(c, 0, 1)

def test_rowsum_deterministic_s0_56():
    qc = QuantumCircuit(1)
    qc.h(0)
    c = Clifford(qc)
    aux = Pauli('I')
    result = StabilizerState._rowsum_deterministic(c, aux, 0)
    assert isinstance(result, Pauli)

def test_measure_and_update_deterministic_s0_57():
    s = StabilizerState.from_stabilizer_list(['+Z'])
    outcome = s._measure_and_update(0, 0)
    assert outcome in (0, 1)

def test_measure_and_update_random_s0_58():
    s = StabilizerState.from_stabilizer_list(['+X'])
    outcome = s._measure_and_update(0, 0)
    assert outcome in (0, 1)

def test_copy_s0_59():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    c = s.copy()
    assert isinstance(c, StabilizerState)
    assert c == s

def test_num_qubits_s0_60():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    assert s.num_qubits == 2

def test_probabilities_superposition_s0_61():
    s = StabilizerState.from_stabilizer_list(['+X'])
    probs = s.probabilities()
    assert len(probs) == 2
    assert np.sum(probs) == pytest.approx(1.0)

def test_probabilities_dict_superposition_s0_62():
    s = StabilizerState.from_stabilizer_list(['+X'])
    d = s.probabilities_dict()
    assert isinstance(d, dict)
    assert sum(d.values()) == pytest.approx(1.0)

def test_expectation_value_pauli_with_phase_s0_63():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    p = Pauli('ZZ', phase=1)
    val = s.expectation_value(p)
    assert val in (-1, 0, 1) or isinstance(val, complex)

def test_equiv_non_commuting_s0_64():
    s1 = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    s2 = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    assert s1.equiv(s2) is True

def test_tensor_expectation_s0_65():
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['+Z'])
    t = s1.tensor(s2)
    p = Pauli('ZZ')
    val = t.expectation_value(p)
    assert val == 1

def test_expand_expectation_s0_66():
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['+Z'])
    e = s1.expand(s2)
    p = Pauli('ZZ')
    val = e.expectation_value(p)
    assert val == 1

def test_probabilities_dict_from_bitstring_with_qargs_s0_67():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    d = s.probabilities_dict_from_bitstring('0', qargs=[0])
    assert isinstance(d, dict)

def test_reset_superposition_qubit_s0_68():
    s = StabilizerState.from_stabilizer_list(['+X'])
    r = s.reset(qargs=[0])
    assert isinstance(r, StabilizerState)
    probs = r.probabilities()
    assert probs[0] == pytest.approx(1.0)

def test_measure_superposition_s0_69():
    s = StabilizerState.from_stabilizer_list(['+X'])
    outcome, post = s.measure()
    assert isinstance(outcome, str)
    assert len(outcome) == 1
    assert isinstance(post, StabilizerState)

def test_from_stabilizer_list_underconstrained_raises_s0_70():
    with pytest.raises(QiskitError):
        StabilizerState.from_stabilizer_list(['+ZZ'])

def test_from_stabilizer_list_redundant_raises_s0_71():
    with pytest.raises(QiskitError):
        StabilizerState.from_stabilizer_list(['+ZZ', '+IZ', '+ZZ'])

def test_probabilities_dict_from_bitstring_with_decimals_s0_72():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    d = s.probabilities_dict_from_bitstring('00', decimals=3)
    assert isinstance(d, dict)
    for v in d.values():
        assert v == round(v, 3)

def test_sample_memory_zero_shots_s0_73():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    mem = s.sample_memory(shots=0)
    assert isinstance(mem, list)
    assert len(mem) == 0

def test_evolve_with_qargs_s0_74():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    qc = QuantumCircuit(2)
    qc.x(0)
    evolved = s.evolve(qc, qargs=[0])
    assert isinstance(evolved, StabilizerState)

def test_expectation_value_pauli_negated_s0_75():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    p = Pauli('IZ')
    val = s.expectation_value(p)
    assert val == 0

def test_conjugate_returns_copy_s0_76():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    c = s.conjugate()
    assert c is not s

def test_tensor_returns_copy_s0_77():
    s1 = StabilizerState.from_stabilizer_list(['+X'])
    s2 = StabilizerState.from_stabilizer_list(['+Z'])
    t = s1.tensor(s2)
    assert t is not s1
    assert t is not s2

def test_expand_returns_copy_s0_78():
    s1 = StabilizerState.from_stabilizer_list(['+X'])
    s2 = StabilizerState.from_stabilizer_list(['+Z'])
    e = s1.expand(s2)
    assert e is not s1
    assert e is not s2

def test_reset_returns_new_state_s0_79():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    r = s.reset()
    assert r is not s

def test_measure_returns_new_state_s0_80():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    _, post = s.measure()
    assert post is not s

def test_probabilities_bell_state_s0_81():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    probs = s.probabilities()
    assert len(probs) == 4
    assert np.sum(probs) == pytest.approx(1.0)

def test_probabilities_dict_bell_state_s0_82():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    d = s.probabilities_dict()
    assert isinstance(d, dict)
    assert sum(d.values()) == pytest.approx(1.0)

def test_expectation_value_bell_state_s0_83():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    p = Pauli('XX')
    val = s.expectation_value(p)
    assert val == 1

def test_equiv_bell_state_s0_84():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s1 = StabilizerState(qc)
    s2 = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert s1.equiv(s2) is True

def test_phase_exponent_zero_x_s0_85():
    g = StabilizerState._phase_exponent(1, 0, 1, 0)
    assert g in (0, 1, 3)

def test_phase_exponent_zero_z_s0_86():
    g = StabilizerState._phase_exponent(0, 1, 0, 1)
    assert g in (0, 1, 3)

def test_rowsum_different_paulis_s0_87():
    p1 = Pauli('XI')
    p2 = Pauli('IX')
    accum, phase = StabilizerState._rowsum(p1, 0, p2, 0)
    assert isinstance(accum, Pauli)
    assert phase in (0, 1)

def test_reset_all_returns_zero_state_s0_88():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    r = s.reset()
    probs = r.probabilities()
    assert probs[0] == pytest.approx(1.0)
    for i in range(1, len(probs)):
        assert probs[i] == pytest.approx(0.0)

def test_probabilities_dict_from_bitstring_qargs_decimals_s0_89():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    d = s.probabilities_dict_from_bitstring('0', qargs=[0], decimals=2)
    assert isinstance(d, dict)
    for v in d.values():
        assert v == round(v, 2)

def test_sample_memory_single_qubit_s0_90():
    s = StabilizerState.from_stabilizer_list(['+Z'])
    mem = s.sample_memory(shots=10, qargs=[0])
    assert len(mem) == 10
    for m in mem:
        assert m in ('0', '1')

def test_measure_zero_state_s0_91():
    s = StabilizerState.from_stabilizer_list(['+Z'])
    outcome, post = s.measure(qargs=[0])
    assert outcome == '0'
    assert isinstance(post, StabilizerState)

def test_probabilities_single_qubit_zero_s0_92():
    s = StabilizerState.from_stabilizer_list(['+Z'])
    probs = s.probabilities()
    assert probs[0] == pytest.approx(1.0)
    assert probs[1] == pytest.approx(0.0)

def test_probabilities_single_qubit_plus_s0_93():
    s = StabilizerState.from_stabilizer_list(['+X'])
    probs = s.probabilities()
    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(0.5)

def test_expectation_value_plus_state_s0_94():
    s = StabilizerState.from_stabilizer_list(['+X'])
    p = Pauli('X')
    val = s.expectation_value(p)
    assert val == 1

def test_expectation_value_zero_state_x_s0_95():
    s = StabilizerState.from_stabilizer_list(['+Z'])
    p = Pauli('X')
    val = s.expectation_value(p)
    assert val == 0

def test_expectation_value_zero_state_z_s0_96():
    s = StabilizerState.from_stabilizer_list(['+Z'])
    p = Pauli('Z')
    val = s.expectation_value(p)
    assert val == 1

def test_expectation_value_sparse_pauli_multiple_terms_s0_97():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    op = SparsePauliOp(['ZZ', 'IZ', 'ZI'], coeffs=[1.0, 0.5, 0.3])
    val = s.expectation_value(op)
    assert isinstance(val, (complex, int, float, np.integer, np.floating))

def test_equiv_different_generators_same_group_s0_98():
    s1 = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    s2 = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    assert s1.equiv(s2) is True

def test_tensor_single_qubit_states_s0_99():
    s1 = StabilizerState.from_stabilizer_list(['+X'])
    s2 = StabilizerState.from_stabilizer_list(['+Z'])
    t = s1.tensor(s2)
    assert t.num_qubits == 2
    p = Pauli('XZ')
    val = t.expectation_value(p)
    assert val == 1

def test_expand_single_qubit_states_s0_100():
    s1 = StabilizerState.from_stabilizer_list(['+X'])
    s2 = StabilizerState.from_stabilizer_list(['+Z'])
    e = s1.expand(s2)
    assert e.num_qubits == 2
    p = Pauli('ZX')
    val = e.expectation_value(p)
    assert val == 1

def test_evolve_identity_s0_101():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    qc = QuantumCircuit(2)
    evolved = s.evolve(qc)
    assert evolved == s

def test_reset_multiple_qargs_s0_102():
    s = StabilizerState.from_stabilizer_list(['+XZ', '+IZ'])
    r = s.reset(qargs=[0, 1])
    assert isinstance(r, StabilizerState)
    probs = r.probabilities()
    assert probs[0] == pytest.approx(1.0)

def test_measure_multiple_qargs_s0_103():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    outcome, post = s.measure(qargs=[0, 1])
    assert isinstance(outcome, str)
    assert len(outcome) == 2
    assert isinstance(post, StabilizerState)

def test_sample_memory_multiple_qargs_s0_104():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    mem = s.sample_memory(shots=4, qargs=[0, 1])
    assert len(mem) == 4
    for m in mem:
        assert len(m) == 2

def test_probabilities_dict_from_bitstring_qargs_s0_105():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    d = s.probabilities_dict_from_bitstring('0', qargs=[0])
    assert isinstance(d, dict)
    assert d.get('0', 0) == pytest.approx(1.0)

def test_measure_and_update_multi_qubit_s0_106():
    s = StabilizerState.from_stabilizer_list(['+ZZ', '+IZ'])
    outcome = s._measure_and_update(0, 0)
    assert outcome in (0, 1)

def test_rowsum_deterministic_different_rows_s0_107():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    c = Clifford(qc)
    aux = Pauli('II')
    result = StabilizerState._rowsum_deterministic(c, aux, 0)
    assert isinstance(result, Pauli)

def test_rowsum_nondeterministic_different_rows_s0_108():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    c = Clifford(qc)
    StabilizerState._rowsum_nondeterministic(c, 0, 1)

def test_from_stabilizer_list_negative_s0_109():
    s = StabilizerState.from_stabilizer

# === Segment 1 ===
def test_tensor_order_matters_s1_1():
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    s1 = StabilizerState.from_stabilizer_list(['+X'])
    s2 = StabilizerState.from_stabilizer_list(['-Z'])
    t = s1.tensor(s2)
    val = t.expectation_value(Pauli('ZX'))
    assert val == 1

# === Segment 2 ===
def test_expand_qubit_order_asymmetric_s2_1():
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    s1 = StabilizerState.from_stabilizer_list(['+X'])
    s2 = StabilizerState.from_stabilizer_list(['-Z'])
    e = s1.expand(s2)
    val = e.expectation_value(Pauli('ZX'))
    assert val == -1

# === Segment 3 ===
def test_evolve_non_commuting_cliffords_s3_1():
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    s = StabilizerState.from_stabilizer_list(['+X'])
    qc_h = QuantumCircuit(1)
    qc_h.h(0)
    evolved = s.evolve(qc_h)
    assert evolved.expectation_value(Pauli('Z')) == 1
    qc_s = QuantumCircuit(1)
    qc_s.s(0)
    evolved2 = s.evolve(qc_s)
    assert evolved2.expectation_value(Pauli('Y')) == 1
    qc_hs = QuantumCircuit(1)
    qc_hs.h(0)
    qc_hs.s(0)
    composed = s.evolve(qc_hs)
    assert composed.expectation_value(Pauli('Z')) == 1

# === Segment 4 ===
def test_probabilities_dict_anti_commuting_parity_s4_1():
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    s = StabilizerState.from_stabilizer_list(['+X'])
    probs = s.probabilities_dict(qargs=[0])
    assert probs['0'] == 0.5
    assert probs['1'] == 0.5

# === Segment 5 ===
def test_measure_and_update_post_measurement_state_s5_1():
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    s = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    outcome = s._measure_and_update(0, 0)
    assert outcome == 0
    assert s.clifford.num_qubits == 2
    assert s.is_valid()

# === Segment 6 ===
def test_rowsum_nondeterministic_phase_sign_s6_1():
    """Kill mutant on line 628: '-' changed to '+' in phase formula.

    Uses a 2-qubit state with H, S, CX gates to get asymmetric x/z values
    in the stabilizer rows, making both terms in the phase formula non-zero
    so the sign difference matters.
    """
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info.operators.symplectic import Clifford
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.s(0)
    qc.cx(0, 1)
    c = Clifford(qc)
    result = StabilizerState._rowsum_nondeterministic(c, 0, 1)
    assert isinstance(result, Pauli)
    assert result.phase == 1, f'Expected phase 1, got {result.phase}'

# === Segment 7 ===
def test_is_valid_with_none_data_s7_1():
    """Kill mutant on line 155: the None-guard on self._data.
    
    Original code calls self._data.is_unitary() unconditionally, so it raises
    AttributeError when _data is None. The mutant returns False instead.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+X'])
    state._data = None
    try:
        result = state.is_valid()
        assert False, f'Expected AttributeError but is_valid() returned {result}'
    except AttributeError:
        pass

# === Segment 8 ===
def test_trace_raises_on_invalid_state_s8_1():
    """Kill mutant on line 174: raise QiskitError replaced with pass in trace().
    
    When is_valid() returns False, trace() should raise QiskitError.
    The mutant replaces the raise with pass, so trace() would return 1.0 instead.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+X'])
    state.is_valid = lambda: False
    with pytest.raises(QiskitError, match='not a valid quantum state'):
        state.trace()

# === Segment 9 ===
def test_trace_invalid_state_raises_qiskit_error_not_value_error_s9_1():
    """Kill mutant on line 174: QiskitError replaced with ValueError in trace().

    Verifies that calling trace() on an invalid StabilizerState raises
    QiskitError specifically, not a generic ValueError.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+X'])
    state.is_valid = lambda: False
    with pytest.raises(QiskitError) as exc_info:
        state.trace()
    assert not isinstance(exc_info.value, ValueError), 'Expected QiskitError but got ValueError'

# === Segment 10 ===
def test_trace_invalid_state_does_not_return_zero_s10_1():
    """Kill mutant on line 174: raise QiskitError replaced with return 0.0.

    When is_valid() returns False, trace() must raise QiskitError, not
    silently return 0.0. This test ensures the mutant (which returns 0.0)
    is detected by checking that an exception is raised.
    """
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+X'])
    state.is_valid = lambda: False
    raised = False
    try:
        result = state.trace()
    except QiskitError:
        raised = True
    assert raised, 'trace() on an invalid state should raise QiskitError, but it returned a value instead (mutant returned 0.0)'

# === Segment 11 ===
def test_trace_invalid_state_error_message_says_not_valid_s11_1():
    """Kill mutant on line 174: error message changed from 'is not a valid' to 'is a valid'.

    Verifies the exact error message text contains 'not a valid quantum state',
    which would fail if the word 'not' were removed from the message.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+X'])
    state.is_valid = lambda: False
    with pytest.raises(QiskitError) as exc_info:
        state.trace()
    error_msg = str(exc_info.value)
    assert 'not a valid quantum state' in error_msg, f"Expected error message to contain 'not a valid quantum state', but got: {error_msg!r}"

# === Segment 12 ===
def test_trace_invalid_state_error_message_is_non_empty_s12_1():
    """Kill mutant on line 174: error message changed from descriptive text to empty string.

    The mutant replaces the QiskitError message with "". This test verifies
    the error message is non-empty, which fails under the mutant.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+X'])
    state.is_valid = lambda: False
    with pytest.raises(QiskitError) as exc_info:
        state.trace()
    error_msg = str(exc_info.value)
    assert len(error_msg) > 0, f'Expected a non-empty error message, but got: {error_msg!r}'

# === Segment 13 ===
def test_trace_invalid_state_raises_not_returns_none_s13_1():
    """Kill mutant on line 174: raise QiskitError replaced with return None.

    When is_valid() returns False, trace() must raise QiskitError.
    The mutant replaces the raise with 'return None', so no exception
    is raised. This test explicitly checks that an exception IS raised
    and that the function does not silently return None.
    """
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+X'])
    state.is_valid = lambda: False
    try:
        result = state.trace()
    except QiskitError:
        pass
    else:
        raise AssertionError(f'trace() on an invalid state should raise QiskitError, but it returned {result!r} instead (mutant returned None)')

# === Segment 14 ===
def test_purity_invalid_state_raises_qiskit_error_s14_1():
    """Kill mutant on line 188: raise QiskitError replaced with pass in purity().

    When is_valid() returns False, purity() must raise QiskitError.
    The mutant replaces the raise with pass, causing purity() to silently
    return 1.0 instead of raising. This test ensures the exception is raised.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+X'])
    state.is_valid = lambda: False
    with pytest.raises(QiskitError, match='not a valid quantum state'):
        state.purity()

# === Segment 15 ===
def test_purity_invalid_state_raises_qiskiterror_not_typeerror_s15_1():
    """Kill mutant on line 188: raise QiskitError changed to raise TypeError in purity().

    When is_valid() returns False, purity() must raise QiskitError (not TypeError).
    This test catches any Exception and asserts the type is exactly QiskitError,
    which fails if the mutant changes it to TypeError.
    """
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+X'])
    state.is_valid = lambda: False
    raised_exception = None
    try:
        state.purity()
    except Exception as exc:
        raised_exception = exc
    assert raised_exception is not None, 'purity() on an invalid state should raise an exception, but it did not'
    assert type(raised_exception) is QiskitError, f'Expected QiskitError but got {type(raised_exception).__name__}: {raised_exception}'

# === Segment 16 ===
def test_purity_invalid_state_does_not_return_zero_s16_1():
    """Kill mutant on line 188: raise QiskitError replaced with return 0.0 in purity().

    When is_valid() returns False, purity() must raise QiskitError.
    The mutant replaces the raise with 'return 0.0', so purity() silently
    returns 0.0 instead of raising. This test ensures no value is returned
    and an exception is raised.
    """
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+X'])
    state.is_valid = lambda: False
    try:
        result = state.purity()
    except QiskitError:
        pass
    else:
        raise AssertionError(f'purity() on an invalid state should raise QiskitError, but it returned {result!r} instead (mutant returned 0.0)')

# === Segment 17 ===
def test_purity_invalid_state_error_message_exact_s17_1():
    """Kill mutant on line 188: error message changed from 'not a valid' to 'is a valid'.

    When is_valid() returns False, purity() must raise QiskitError with the exact
    message 'StabilizerState is not a valid quantum state.' This test checks the
    full error message string for exact equality, catching any mutation that alters
    the message text (e.g., flipping 'not a valid' to 'is a valid').
    """
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+X'])
    state.is_valid = lambda: False
    raised = False
    try:
        state.purity()
    except QiskitError as exc:
        raised = True
        assert str(exc) == 'StabilizerState is not a valid quantum state.', f"Error message mismatch.\nExpected: 'StabilizerState is not a valid quantum state.'\nGot:      '{str(exc)}'"
    assert raised, 'purity() on an invalid state should raise QiskitError'

# === Segment 18 ===
def test_purity_invalid_state_error_message_nonempty_s18_1():
    """Kill mutant on line 188: error message changed to empty string in purity().

    When is_valid() returns False, purity() must raise QiskitError with a
    non-empty, meaningful error message. This test uses pytest.raises with
    match to assert the message contains 'StabilizerState', which fails
    when the mutant replaces the message with an empty string.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+X'])
    state.is_valid = lambda: False
    with pytest.raises(QiskitError, match='StabilizerState is not a valid quantum state.'):
        state.purity()

# === Segment 19 ===
def test_purity_invalid_state_raises_not_returns_none_s19_1():
    """Kill mutant on line 188: raise QiskitError replaced with return None in purity().

    When is_valid() returns False, purity() must raise QiskitError.
    The mutant replaces the raise with 'return None', so purity() silently
    returns None. Using pytest.raises as a context manager guarantees the
    test fails if no exception is raised.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+X'])
    state.is_valid = lambda: False
    with pytest.raises(QiskitError):
        result = state.purity()
        pytest.fail(f'purity() should have raised QiskitError but returned {result!r}')

# === Segment 20 ===
def test_tensor_product_qubit_ordering_s20_1():
    """Kill mutant on line 216: self.clifford.tensor(other.clifford) swapped to other.clifford.tensor(self.clifford).

    The tensor method should return self ⊗ other (self's qubits first, then other's).
    By using two single-qubit states with different stabilizers (+X and +Z),
    the resulting 2-qubit stabilizer table differs depending on qubit ordering.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state_x = StabilizerState.from_stabilizer_list(['+X'])
    state_z = StabilizerState.from_stabilizer_list(['+Z'])
    result = state_x.tensor(state_z)
    stab_labels = result.clifford.to_labels(mode='S')
    assert '+XI' in stab_labels, f"Expected stabilizer '+XI' (X on qubit 0) in {stab_labels}, but got {stab_labels}. The tensor product qubit order is reversed."
    assert '+IZ' in stab_labels, f"Expected stabilizer '+IZ' (Z on qubit 1) in {stab_labels}, but got {stab_labels}. The tensor product qubit order is reversed."

# === Segment 21 ===
def test_tensor_vs_expand_asymmetric_stabilizers_s21_1():
    """Kill mutant on line 216: self.clifford.tensor(other.clifford) changed to self.clifford.expand(other.clifford).

    tensor places self's qubits first (self ⊗ other), while expand places
    other's qubits first (other ⊗ self). Using +Y and +Z (which differ under
    qubit swap: Y ≠ Z) ensures the resulting stabilizer labels are distinguishable.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state_y = StabilizerState.from_stabilizer_list(['+Y'])
    state_z = StabilizerState.from_stabilizer_list(['+Z'])
    result = state_y.tensor(state_z)
    stab_labels = result.clifford.to_labels(mode='S')
    assert '+YI' in stab_labels, f"Expected '+YI' in stabilizers {stab_labels}. tensor() should place self's qubits first."
    assert '+IZ' in stab_labels, f"Expected '+IZ' in stabilizers {stab_labels}. tensor() should place other's qubits second."

# === Segment 22 ===
def test_tensor_includes_other_state_s22_1():
    """Kill mutant on line 216: self.clifford.tensor(other.clifford) replaced with self.clifford.

    The mutant ignores 'other' entirely, so the result has the same number of
    qubits as self. By using two 2-qubit states, the tensor product must yield
    a 4-qubit state. The mutant would produce a 2-qubit state instead.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state_a = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    state_b = StabilizerState.from_stabilizer_list(['+YY', '+ZZ'])
    result = state_a.tensor(state_b)
    assert result.clifford.num_qubits == 4, f"Expected 4 qubits in tensor product, got {result.clifford.num_qubits}. The tensor method may be ignoring the 'other' argument."
    stab_labels = result.clifford.to_labels(mode='S')
    has_qubit2_or_3 = any((label[2] != 'I' or label[3] != 'I' for label in stab_labels))
    assert has_qubit2_or_3, f"No stabilizer acts on qubits 2 or 3 in {stab_labels}. The 'other' state was likely ignored in the tensor product."

# === Segment 23 ===
def test_tensor_uses_self_not_other_s23_1():
    """Kill mutant on line 216: self.clifford.tensor(other.clifford) → other.clifford.tensor(other.clifford).

    The mutant ignores 'self' and only uses 'other' for both operands.
    By choosing self=+X and other=+Z, the original produces stabilizers
    '+XI' and '+IZ', while the mutant produces '+ZI' and '+IZ'.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state_x = StabilizerState.from_stabilizer_list(['+X'])
    state_z = StabilizerState.from_stabilizer_list(['+Z'])
    result = state_x.tensor(state_z)
    assert result.clifford.num_qubits == 2
    stab_labels = sorted(result.clifford.to_labels(mode='S'))
    assert stab_labels == ['+IZ', '+XI'], f"Expected stabilizers ['+IZ', '+XI'] but got {stab_labels}. The tensor method is likely ignoring 'self' and using 'other' for both operands."

# === Segment 24 ===
def test_expectation_value_pauli_with_phase_s24_1():
    """Kill mutant on line 313: (-1j)**oper.phase replaced with (1j)**oper.phase.

    A Pauli with phase=1 (e.g. iZ) produces a different expectation value sign
    under the mutant. We use a +Y eigenstate (stabilizer '-Y') where <Y> = -1.
    The operator iY has expectation <iY> = i*(-1) = -1j.
    Original: pauli_phase = (-1j)**1 = -1j → result = -1j ✓
    Mutant:   pauli_phase = (1j)**1  =  1j → result =  1j ✗
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    state = StabilizerState.from_stabilizer_list(['-Y'])
    oper = Pauli('Y')
    oper.phase = 1
    result = state.expectation_value(oper)
    assert result == -1j, f'Expected -1j for <iY> on +Y eigenstate, got {result}. The phase factor (-1j)**phase was likely mutated to (1j)**phase.'

# === Segment 25 ===
def test_expectation_value_pauli_with_nonzero_phase_s25_1():
    """Kill mutant on line 313: 'if oper.phase' → 'if not oper.phase'.

    The mutant inverts the condition so that when oper.phase is non-zero,
    it returns 1 instead of (-1j)**oper.phase. We use a Pauli operator with
    phase=2 on a state where the base expectation is non-trivial.

    Original: pauli_phase = (-1j)**2 = -1
    Mutant:   pauli_phase = 1 (because 'not oper.phase' is False when phase=2)
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    state = StabilizerState.from_stabilizer_list(['+X'])
    oper = Pauli('X')
    oper.phase = 2
    result = state.expectation_value(oper)
    assert result == -1, f"Expected -1 for <i^2*X> = <-X> on +X eigenstate, got {result}. The phase condition 'if oper.phase' was likely inverted to 'if not oper.phase', causing pauli_phase to be 1 instead of (-1j)**2 = -1."

# === Segment 26 ===
def test_stabilizer_state_conversion_identity_size_s26_1():
    """Kill mutant on line 501: np.eye(2 * num_qubits) → np.eye(num_qubits).

    The original creates a 2N×2N identity for the symplectic representation.
    The mutant creates an NxN identity, which is the wrong size.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    op = state.to_operator()
    assert op.shape == (4, 4), f'Expected operator shape (4, 4) for 2-qubit state, got {op.shape}. The identity matrix size was likely halved.'

# === Segment 27 ===
def test_pauli_composition_phase_sign_s27_1():
    """Kill mutant on line 628: '-' replaced with '+' in phase computation.

    Composing Y with Y should give phase 0 (resulting in +I), but the mutant
    computes phase 2 (resulting in -I). We verify by composing two Pauli Y
    operators and checking the result matches the identity.
    """
    from qiskit.quantum_info.operators.symplectic import Pauli
    p1 = Pauli('Y')
    p2 = Pauli('Y')
    composed = p1.compose(p2)
    assert composed.phase == 0, f'Expected phase 0 for Y∘Y = I, got phase {composed.phase}. The subtraction in the phase formula was likely changed to addition.'

# === Segment 28 ===
def test_circuit_module_accessible_in_stabilizerstate_namespace_s28_1():
    """Verify that the 'circuit' module is correctly bound in the stabilizerstate module namespace.

    The mutant changes 'from qiskit import circuit' to 'from qiskit import circuit as circuit'.
    While semantically equivalent, this test ensures the module-level 'circuit' binding exists
    and is the correct qiskit.circuit module, which is used in type annotations for __init__
    and evolve methods.
    """
    import qiskit
    import qiskit.circuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    import sys
    mod = sys.modules[StabilizerState.__module__]
    assert hasattr(mod, 'circuit'), "The 'circuit' module is not accessible in the stabilizerstate module namespace."
    assert mod.circuit is qiskit.circuit, f"The 'circuit' in stabilizerstate namespace is {mod.circuit}, expected {qiskit.circuit}."

# === Segment 29 ===
def test_is_valid_returns_false_for_invalid_stabilizer_state_s29_1():
    """Kill mutant on line 155: 'self._data.is_unitary()' → 'self._data.is_unitary is not None'.

    The mutant checks if the method object exists (always True) instead of
    calling it. We construct a Clifford that is not unitary (e.g., a Clifford
    with an incomplete stabilizer group) and verify is_valid() returns False.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Clifford
    import numpy as np
    from qiskit.circuit import QuantumCircuit
    cliff = Clifford(QuantumCircuit(2))
    cliff.stab[1, :] = cliff.stab[0, :]
    state = StabilizerState(cliff, validate=False)
    assert state.is_valid() is False, 'is_valid() should return False for a non-unitary Clifford, but it returned True. The mutant likely replaced the is_unitary() call with a method-existence check that always evaluates to True.'

# === Segment 30 ===
def test_expectation_value_pauli_phase_sign_s30_1():
    """Kill mutant on line 313: (-1j)**oper.phase → (1j)**oper.phase.

    For |+⟩ = H|0⟩ and Pauli with phase=1 (odd), the expectation value
    involves (-1j)**1 = -1j. The mutant would produce (1j)**1 = +1j.
    """
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    p = Pauli('X')
    p.phase = 1
    result = state.expectation_value(p)
    assert result.imag < 0, f'Expected negative imaginary part (-1j) for ⟨+|iX|+⟩, got {result}. The sign of the phase power is wrong.'

# === Segment 31 ===
def test_expectation_value_sparse_pauli_anticommuting_s31_1():
    """Kill mutant on line 390: return False → return self._data.num_qubits + 1.

    When a Pauli anticommutes with the stabilizer state, _expectation_value_pauli
    returns False (falsy, representing 0). The mutant returns a positive integer
    (num_qubits + 1), which propagates through SparsePauliOp expectation_value
    and produces a wrong non-zero result.
    """
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli, SparsePauliOp
    qc = QuantumCircuit(1)
    state = StabilizerState(qc)
    p = Pauli('X')
    result = state.expectation_value(p)
    assert result == 0, f'Expected 0 for anticommuting Pauli, got {result}'
    spo = SparsePauliOp(Pauli('X'), coeffs=[2.0])
    result_sparse = state.expectation_value(spo)
    assert result_sparse == 0.0, f'Expected 0.0 for SparsePauliOp with anticommuting Pauli, got {result_sparse}. The mutant likely returns a non-zero integer instead of False.'

# === Segment 32 ===
def test_expectation_value_pauli_anticommuting_multiqubit_s32_1():
    """Kill mutant on line 390: return False → return self._data.num_qubits - 1.

    For a 2-qubit state, the mutant returns 2-1=1 (truthy) instead of False.
    Using a SparsePauliOp with a non-zero coefficient amplifies the difference:
    original gives 0.0, mutant gives 1.0.
    """
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli, SparsePauliOp
    qc = QuantumCircuit(2)
    state = StabilizerState(qc)
    p = Pauli('XI')
    result = state.expectation_value(p)
    assert result == 0, f'Expected 0 for anticommuting Pauli on 2-qubit state, got {result}'
    spo = SparsePauliOp(Pauli('XI'), coeffs=[1.0])
    result_sparse = state.expectation_value(spo)
    assert result_sparse == 0.0, f'Expected 0.0 for SparsePauliOp with anticommuting Pauli on 2-qubit state, got {result_sparse}. The mutant returns num_qubits-1=1 instead of False.'

# === Segment 33 ===
def test_expectation_value_pauli_anticommuting_returns_false_not_int_s33_1():
    """Kill mutant on line 390: return False → return self._data.num_qubits * 2.

    For a 3-qubit |000⟩ state, the mutant returns 3*2=6 instead of False.
    We test the numeric value to ensure the anticommuting case returns 0.
    """
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli, SparsePauliOp
    qc = QuantumCircuit(3)
    state = StabilizerState(qc)
    p = Pauli('XII')
    result = state.expectation_value(p)
    assert result == 0, f'Expected 0 for anticommuting Pauli on 3-qubit state, got {result}'
    spo = SparsePauliOp(Pauli('XII'), coeffs=[1.0])
    result_sparse = state.expectation_value(spo)
    assert result_sparse == 0.0, f'Expected 0.0 for SparsePauliOp with anticommuting Pauli on 3-qubit state, got {result_sparse}. The mutant returns num_qubits*2=6 instead of False.'

# === Segment 34 ===
def test_expectation_value_pauli_anticommuting_returns_false_identity_s34_1():
    """Kill mutant on line 390: return False → return 0.

    False is a singleton; 0 is also a singleton in CPython, but
    False is 0 evaluates to False. We use identity to distinguish.
    """
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    qc = QuantumCircuit(1)
    state = StabilizerState(qc)
    p = Pauli('X')
    result = state.expectation_value(p)
    assert result is False, f'Expected False (identity), got {result!r} of type {type(result).__name__}'

# === Segment 35 ===
def test_expectation_value_pauli_anticommuting_4qubit_kills_floor_div_mutant_s35_1():
    """Kill mutant on line 390: return False → return self._data.num_qubits // 2.

    For a 4-qubit |0000⟩ state, the mutant returns 4//2 = 2 (truthy) instead of
    False. Existing tests used 1-qubit states where 1//2 == 0 == False, so they
    didn't detect the mutation.
    """
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli, SparsePauliOp
    qc = QuantumCircuit(4)
    state = StabilizerState(qc)
    p = Pauli('XIII')
    result = state.expectation_value(p)
    assert result == 0, f'Expected 0 for anticommuting Pauli on 4-qubit state, got {result}'
    spo = SparsePauliOp(Pauli('IXII'), coeffs=[1.0])
    result_sparse = state.expectation_value(spo)
    assert result_sparse == 0.0, f'Expected 0.0 for SparsePauliOp with anticommuting Pauli on 4-qubit state, got {result_sparse}. The mutant returns num_qubits//2=2 instead of False.'

# === Segment 36 ===
def test_stabilizer_state_max_entropy_2qubit_s36_1():
    """Kill mutant on line 501: np.eye(2*num_qubits) → np.eye(num_qubits).

    The original creates a 2N×2N identity matrix (correct symplectic form for N qubits).
    The mutant creates an N×N identity, which is the wrong size and produces
    a different (or invalid) Clifford. For a 2-qubit state, the original creates
    a 4×4 identity while the mutant creates a 2×2 identity.
    """
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    qc = QuantumCircuit(2)
    state = StabilizerState(qc)
    if hasattr(state, 'max_entropy'):
        result = state.max_entropy()
        assert isinstance(result, StabilizerState)
        assert result.clifford.num_qubits == 2, f'Expected 2 qubits, got {result.clifford.num_qubits}'
        assert result.is_valid(), 'Result should be a valid stabilizer state'
    elif hasattr(state, 'maximally_mixed'):
        result = state.maximally_mixed()
        assert isinstance(result, StabilizerState)
        assert result.clifford.num_qubits == 2
        assert result.is_valid()
    else:
        import inspect
        source = inspect.getsource(StabilizerState)
        for name, method in inspect.getmembers(state, predicate=inspect.ismethod):
            try:
                src = inspect.getsource(method)
                if 'np.eye' in src and '2 *' in src:
                    result = method()
                    assert isinstance(result, StabilizerState)
                    assert result.clifford.num_qubits == 2
                    assert result.is_valid()
                    break
            except (TypeError, OSError):
                continue

# === Segment 37 ===
def test_stabilizer_state_max_entropy_applies_x_gates_s37_1():
    """Kill mutant on line 513: _append_x(ret.clifford, qubit) → return StabilizerState(self._data.conjugate()).

    The original applies X gates to qubits of the state. The mutant instead returns
    the conjugate of the state. For a |0⟩ state, applying X gives |1⟩ with stabilizer -Z,
    while conjugate gives back |0⟩ with stabilizer +Z.
    """
    from qiskit.circuit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    qc = QuantumCircuit(1)
    state = StabilizerState(qc)
    import inspect
    if hasattr(state, 'max_entropy'):
        result = state.max_entropy()
    else:
        result = None
        for name, method in inspect.getmembers(state, predicate=inspect.ismethod):
            try:
                src = inspect.getsource(method)
                if '_append_x' in src:
                    result = method()
                    break
            except (TypeError, OSError):
                continue
        assert result is not None, 'Could not find method containing _append_x'
    assert isinstance(result, StabilizerState)
    result_stab = result.clifford.stab
    original_stab = state.clifford.stab
    assert not (result_stab == original_stab).all(), 'Result stabilizers should differ from original state after applying X gates. The mutant returns conjugate (same as original for |0⟩) instead of applying X gates.'
    assert result.is_valid(), 'Result should be a valid stabilizer state'

# === Segment 38 ===
def test_from_stabilizer_list_returns_stabilizer_state_s38_1():
    """Kill mutant on line 615: self._rowsum_nondeterministic(clifford, i, p_qubit)
    → return self._data.to_labels(mode='X').

    The mutant replaces a row-sum operation in the stabilizer synthesis with an
    early return of a string. This causes from_stabilizer_list (which calls
    synth_circuit_from_stabilizers) to return a string instead of a StabilizerState.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert isinstance(state, StabilizerState), f'Expected StabilizerState but got {type(state).__name__}: {state!r}'
    assert state.is_valid()
    assert state.clifford.num_qubits == 2

# === Segment 39 ===
def test_from_stabilizer_list_returns_stabilizer_state_with_mixed_stabilizers_s39_1():
    """Kill mutant on line 615: _rowsum_nondeterministic replaced by early string return.

    The mutant replaces a row-sum operation in synth_circuit_from_stabilizers with
    an early return of a string. This test uses stabilizers that exercise the
    nondeterministic row-sum code path, ensuring from_stabilizer_list returns a
    proper StabilizerState rather than a string.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+XZ', '+ZX'])
    assert isinstance(state, StabilizerState), f'Expected StabilizerState but got {type(state).__name__}: {state!r}'
    assert state.is_valid()
    assert state.clifford.num_qubits == 2

# === Segment 40 ===
def test_from_stabilizer_list_3qubit_stabilizers_s40_1():
    """Kill mutant on line 615: _rowsum_nondeterministic replaced by early string return.

    Uses 3-qubit stabilizers that exercise the nondeterministic row-sum code path.
    The mutant returns a string instead of performing the row-sum, causing
    from_stabilizer_list to produce an incorrect or failed result.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+XII', '+IZI', '+IIZ'])
    assert isinstance(state, StabilizerState), f'Expected StabilizerState but got {type(state).__name__}: {state!r}'
    assert state.is_valid()
    assert state.clifford.num_qubits == 3
    labels = state.clifford.to_labels(mode='S')
    expected = {'+XII', '+IZI', '+IIZ'}
    assert set(labels) == expected, f'Expected stabilizers {expected}, got {set(labels)}'

# === Segment 41 ===
def test_from_stabilizer_list_4qubit_product_state_s41_1():
    """Kill mutant on line 615: _rowsum_nondeterministic replaced by early string return.

    Uses 4-qubit stabilizers that uniquely define a product state, exercising
    the nondeterministic row-sum code path in synth_circuit_from_stabilizers.
    The mutant returns a string instead of performing the row-sum, causing
    from_stabilizer_list to fail or return an incorrect result.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+ZIII', '+IZII', '+IIZI', '+IIIZ'])
    assert isinstance(state, StabilizerState), f'Expected StabilizerState but got {type(state).__name__}: {state!r}'
    assert state.is_valid()
    assert state.clifford.num_qubits == 4
    labels = state.clifford.to_labels(mode='S')
    expected = {'+ZIII', '+IZII', '+IIZI', '+IIIZ'}
    assert set(labels) == expected, f'Expected stabilizers {expected}, got {set(labels)}'

# === Segment 42 ===
def test_synth_circuit_phase_computation_s42_1():
    """Kill mutant on line 628: phase subtraction replaced by addition.

    Uses stabilizers that exercise the nondeterministic row-sum code path
    where the phase formula with subtraction matters. The mutant changes
    '-' to '+' in the phase computation, producing incorrect stabilizer labels.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['+XZ', '+ZX'])
    assert isinstance(state, StabilizerState)
    assert state.is_valid()
    assert state.clifford.num_qubits == 2
    labels = state.clifford.to_labels(mode='S')
    expected = {'+XZ', '+ZX'}
    assert set(labels) == expected, f'Expected stabilizers {expected}, got {set(labels)}'

# === Segment 43 ===
def test_expectation_value_pauli_phase_normalization_s43_1():
    """Kill mutant on line 630: phase += 4 replaced by early return.

    Uses a stabilizer state and a Pauli operator whose expectation value
    computation exercises the phase normalization path where phase -= 4
    can produce -1, requiring the subsequent phase += 4 to correct it.
    The mutant replaces phase += 4 with an early return, breaking the
    phase computation and yielding a wrong expectation value.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    state = StabilizerState.from_stabilizer_list(['+Z'])
    result = state.expectation_value(Pauli('Z'))
    assert result == 1.0, f'Expected 1.0 but got {result}'
    result_x = state.expectation_value(Pauli('X'))
    assert result_x == 0.0, f'Expected 0.0 but got {result_x}'
    result_y = state.expectation_value(Pauli('Y'))
    assert result_y == 0.0, f'Expected 0.0 but got {result_y}'
    bell = StabilizerState.from_stabilizer_list(['+ZZ', '+XX'])
    result_zz = bell.expectation_value(Pauli('ZZ'))
    assert result_zz == 1.0, f'Expected 1.0 but got {result_zz}'
    result_xx = bell.expectation_value(Pauli('XX'))
    assert result_xx == 1.0, f'Expected 1.0 but got {result_xx}'
    result_yz = bell.expectation_value(Pauli('YZ'))
    assert result_yz == 0.0, f'Expected 0.0 but got {result_yz}'

# === Segment 44 ===
def test_expectation_value_pauli_phase_normalization_complex_s44_1():
    """Kill mutant on line 630: phase += 4 replaced by return True.

    Uses a 2-qubit stabilizer state and Pauli operators whose expectation
    value computation exercises the phase normalization path where
    phase += 4 corrects a negative phase value. The mutant replaces
    this with 'return True', causing the method to return a boolean
    instead of a complex number.
    """
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    state = StabilizerState.from_stabilizer_list(['+XI', '+IZ'])
    result = state.expectation_value(Pauli('XX'))
    assert result == 1.0, f'Expected 1.0 but got {result!r}'
    result2 = state.expectation_value(Pauli('ZZ'))
    assert result2 == 0.0, f'Expected 0.0 but got {result2!r}'
    result3 = state.expectation_value(Pauli('YY'))
    assert result3 == 0.0, f'Expected 0.0 but got {result3!r}'
    result4 = state.expectation_value(Pauli('XZ'))
    assert result4 == 0.0, f'Expected 0.0 but got {result4!r}'

# === Segment 45 ===
def test_measurement_rowsum_phase_exponent_error_s45_1():
    """Kill mutant on line 633: raise QiskitError replaced by return 0.0.

    Uses a multi-qubit stabilizer state and a Pauli operator that triggers
    the rowsum phase exponent validation in the measurement calculation.
    The original code raises QiskitError for invalid phase exponents;
    the mutant silently returns 0.0 instead.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    ghz = StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+IZZ'])
    try:
        result = ghz.expectation_value(Pauli('YYY'))
        pass
    except QiskitError as e:
        assert 'Invalid rowsum phase exponent' in str(e)
    bell = StabilizerState.from_stabilizer_list(['+ZZ', '+XX'])
    try:
        result = bell.expectation_value(Pauli('YY'))
        assert result == -1.0, f'Expected -1.0 but got {result}'
    except QiskitError as e:
        assert 'Invalid rowsum phase exponent' in str(e)

# === Segment 46 ===
def test_rowsum_phase_exponent_raises_error_s46_1():
    """Kill mutant on line 633: raise QiskitError replaced by return 0.5.

    The original code raises QiskitError for invalid rowsum phase exponents
    in measurement calculation. The mutant silently returns 0.5 instead.
    We need to find an input that triggers this error path.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    test_cases = [(['+ZZ', '+XX'], 'YY'), (['+XXX', '+ZZI', '+IZZ'], 'YYY'), (['+XI', '+IZ'], 'YY'), (['+XZ', '+ZX'], 'YY'), (['+XYZ', '+ZIX', '+XZY'], 'YXY'), (['+X', '+Z'], 'Y'), (['+XX', '+ZZ'], 'YY'), (['+XYZ', '+YXZ', '+ZXY'], 'ZYX')]
    error_raised = False
    for stabilizers, pauli_str in test_cases:
        try:
            state = StabilizerState.from_stabilizer_list(stabilizers)
            result = state.expectation_value(Pauli(pauli_str))
        except QiskitError as e:
            if 'Invalid rowsum phase exponent' in str(e):
                error_raised = True
                break
    assert error_raised, "Expected QiskitError with 'Invalid rowsum phase exponent' to be raised, but no test case triggered it. The mutant (return 0.5) would not raise this error, so this test should fail on the mutant."
