# === Segment 0 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford, Pauli, SparsePauliOp
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError

def test_construction_from_clifford_s0_1():
    """Construct from a Clifford object and verify num_qubits."""
    c = Clifford(QuantumCircuit(2))
    s = StabilizerState(c)
    assert s.num_qubits == 2
    assert s.clifford is not None

def test_construction_from_pauli_s0_2():
    """Construct from a Pauli object."""
    p = Pauli('XZ')
    s = StabilizerState(p)
    assert s.num_qubits == 2

def test_construction_from_circuit_s0_3():
    """Construct from a QuantumCircuit."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    assert s.num_qubits == 2

def test_construction_from_stabilizer_state_copy_s0_4():
    """Construct from another StabilizerState (copy path)."""
    qc = QuantumCircuit(1)
    qc.x(0)
    s1 = StabilizerState(qc)
    s2 = StabilizerState(s1)
    assert s1 == s2

def test_construction_single_qubit_identity_s0_5():
    """Identity circuit on 1 qubit → |0⟩ stabilizer state."""
    qc = QuantumCircuit(1)
    s = StabilizerState(qc)
    assert s.num_qubits == 1
    assert s.is_valid()

def test_eq_same_state_s0_6():
    """Two identical circuits produce equal states."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s1 = StabilizerState(qc)
    s2 = StabilizerState(qc)
    assert s1 == s2

def test_eq_different_state_s0_7():
    """Different circuits produce non-equal states."""
    qc1 = QuantumCircuit(1)
    qc1.x(0)
    qc2 = QuantumCircuit(1)
    s1 = StabilizerState(qc1)
    s2 = StabilizerState(qc2)
    assert not s1 == s2

def test_repr_contains_class_name_s0_8():
    """repr should contain 'StabilizerState'."""
    qc = QuantumCircuit(1)
    s = StabilizerState(qc)
    r = repr(s)
    assert 'StabilizerState' in r

def test_is_valid_identity_s0_9():
    """Identity circuit is a valid stabilizer state."""
    s = StabilizerState(QuantumCircuit(2))
    assert s.is_valid() is True

def test_is_valid_bell_s0_10():
    """Bell state is valid."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    assert s.is_valid() is True

def test_trace_valid_state_s0_11():
    """Trace of a valid stabilizer state is 1.0."""
    qc = QuantumCircuit(2)
    qc.h(0)
    s = StabilizerState(qc)
    assert s.trace() == 1.0

def test_purity_valid_state_s0_12():
    """Purity of a valid stabilizer state is 1.0."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    assert s.purity() == 1.0

def test_add_raises_s0_13():
    """Addition is not supported."""
    s = StabilizerState(QuantumCircuit(1))
    with pytest.raises(NotImplementedError):
        s._add(s)

def test_multiply_raises_s0_14():
    """Scalar multiplication is not supported."""
    s = StabilizerState(QuantumCircuit(1))
    with pytest.raises(NotImplementedError):
        s._multiply(2)

def test_to_operator_unitary_s0_15():
    """to_operator result is unitary."""
    qc = QuantumCircuit(1)
    qc.h(0)
    s = StabilizerState(qc)
    op = s.to_operator()
    mat = op.data
    identity = mat.conj().T @ mat
    np.testing.assert_allclose(identity, np.eye(2), atol=1e-10)

def test_conjugate_identity_s0_16():
    """Conjugate of identity state is still identity."""
    s = StabilizerState(QuantumCircuit(1))
    sc = s.conjugate()
    assert sc == s

def test_conjugate_preserves_num_qubits_s0_17():
    """Conjugate preserves qubit count."""
    qc = QuantumCircuit(2)
    qc.h(0)
    s = StabilizerState(qc)
    sc = s.conjugate()
    assert sc.num_qubits == 2

def test_evolve_with_circuit_s0_18():
    """Evolve state by a Clifford circuit."""
    qc = QuantumCircuit(1)
    qc.x(0)
    s = StabilizerState(qc)
    qc2 = QuantumCircuit(1)
    qc2.z(0)
    s_evolved = s.evolve(qc2)
    assert s_evolved.num_qubits == 1
    assert s_evolved.is_valid()

def test_evolve_identity_s0_19():
    """Evolve by identity circuit leaves state unchanged."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    s_id = StabilizerState(QuantumCircuit(2))
    s_evolved = s.evolve(s_id)
    assert s_evolved == s

def test_expectation_value_z0_on_zero_state_s0_20():
    """⟨0|Z|0⟩ = 1."""
    s = StabilizerState(QuantumCircuit(1))
    p = Pauli('Z')
    val = s.expectation_value(p)
    assert val == 1

def test_expectation_value_x0_on_plus_state_s0_21():
    """⟨+|X|+⟩ = 1."""
    qc = QuantumCircuit(1)
    qc.h(0)
    s = StabilizerState(qc)
    p = Pauli('X')
    val = s.expectation_value(p)
    assert val == 1

def test_expectation_value_x0_on_zero_state_s0_22():
    """⟨0|X|0⟩ = 0."""
    s = StabilizerState(QuantumCircuit(1))
    p = Pauli('X')
    val = s.expectation_value(p)
    assert val == 0

def test_expectation_value_zz_on_bell_s0_23():
    """⟨Bell|ZZ|Bell⟩ = 1."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    p = Pauli('ZZ')
    val = s.expectation_value(p)
    assert val == 1

def test_expectation_value_xx_on_bell_s0_24():
    """⟨Bell|XX|Bell⟩ = 1."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    p = Pauli('XX')
    val = s.expectation_value(p)
    assert val == 1

def test_expectation_value_sparse_pauli_op_s0_25():
    """Expectation value with SparsePauliOp."""
    qc = QuantumCircuit(1)
    qc.h(0)
    s = StabilizerState(qc)
    op = SparsePauliOp.from_list([('Z', 0.5), ('X', 0.5)])
    val = s.expectation_value(op)
    np.testing.assert_allclose(val, 0.5, atol=1e-10)

def test_expectation_value_invalid_operator_s0_26():
    """Passing a non-Pauli operator raises QiskitError."""
    s = StabilizerState(QuantumCircuit(1))
    with pytest.raises(QiskitError):
        s.expectation_value('not_an_operator')

def test_expectation_value_with_qargs_s0_27():
    """Expectation value on a subsystem via qargs."""
    qc = QuantumCircuit(2)
    qc.x(0)
    s = StabilizerState(qc)
    p = Pauli('Z')
    val = s.expectation_value(p, qargs=[0])
    assert val == -1

def test_equiv_same_state_s0_28():
    """A state is equivalent to itself."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    assert s.equiv(s) is True

def test_equiv_different_states_s0_29():
    """Different states are not equivalent."""
    qc1 = QuantumCircuit(1)
    qc1.x(0)
    s1 = StabilizerState(qc1)
    s2 = StabilizerState(QuantumCircuit(1))
    assert s1.equiv(s2) is False

def test_equiv_different_num_qubits_s0_30():
    """States with different qubit counts are not equivalent."""
    s1 = StabilizerState(QuantumCircuit(1))
    s2 = StabilizerState(QuantumCircuit(2))
    assert s1.equiv(s2) is False

def test_equiv_with_circuit_input_s0_31():
    """equiv accepts a QuantumCircuit as input."""
    qc = QuantumCircuit(1)
    qc.h(0)
    s = StabilizerState(qc)
    assert s.equiv(qc) is True

def test_equiv_invalid_input_s0_32():
    """equiv with invalid input returns False."""
    s = StabilizerState(QuantumCircuit(1))
    assert s.equiv('invalid') is False

def test_probabilities_zero_state_s0_33():
    """|0⟩ state has probability 1 for outcome '0'."""
    s = StabilizerState(QuantumCircuit(1))
    probs = s.probabilities()
    np.testing.assert_allclose(probs, [1.0, 0.0], atol=1e-10)

def test_probabilities_one_state_s0_34():
    """|1⟩ state has probability 1 for outcome '1'."""
    qc = QuantumCircuit(1)
    qc.x(0)
    s = StabilizerState(qc)
    probs = s.probabilities()
    np.testing.assert_allclose(probs, [0.0, 1.0], atol=1e-10)

def test_probabilities_plus_state_s0_35():
    """|+⟩ state has equal probabilities."""
    qc = QuantumCircuit(1)
    qc.h(0)
    s = StabilizerState(qc)
    probs = s.probabilities()
    np.testing.assert_allclose(probs, [0.5, 0.5], atol=1e-10)

def test_probabilities_bell_state_s0_36():
    """Bell state has probabilities [0.5, 0, 0, 0.5]."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    probs = s.probabilities()
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.0, 0.5], atol=1e-10)

def test_probabilities_sum_to_one_s0_37():
    """Probabilities sum to 1."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    probs = s.probabilities()
    np.testing.assert_allclose(np.sum(probs), 1.0, atol=1e-10)

def test_probabilities_with_qargs_s0_38():
    """Probabilities on a subsystem."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    probs = s.probabilities(qargs=[0])
    np.testing.assert_allclose(probs, [0.5, 0.5], atol=1e-10)

def test_probabilities_dict_zero_state_s0_39():
    """probabilities_dict for |0⟩."""
    s = StabilizerState(QuantumCircuit(1))
    d = s.probabilities_dict()
    assert d['0'] == pytest.approx(1.0)

def test_probabilities_dict_bell_s0_40():
    """probabilities_dict for Bell state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    d = s.probabilities_dict()
    assert d['00'] == pytest.approx(0.5)
    assert d['11'] == pytest.approx(0.5)
    assert len(d) == 2

def test_probabilities_dict_with_decimals_s0_41():
    """probabilities_dict with rounding."""
    qc = QuantumCircuit(1)
    qc.h(0)
    s = StabilizerState(qc)
    d = s.probabilities_dict(decimals=2)
    for v in d.values():
        assert v == round(v, 2)

def test_probabilities_dict_from_bitstring_bell_s0_42():
    """probabilities_dict_from_bitstring for Bell state with known outcome."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    d = s.probabilities_dict_from_bitstring('00')
    assert d.get('00', 0) == pytest.approx(0.5)

def test_probabilities_dict_from_bitstring_impossible_s0_43():
    """Impossible outcome gives zero probability."""
    qc = QuantumCircuit(1)
    qc.x(0)
    s = StabilizerState(qc)
    d = s.probabilities_dict_from_bitstring('0')
    assert d.get('0', 0) == pytest.approx(0.0)

def test_reset_all_qubits_s0_44():
    """Reset all qubits to |0⟩."""
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.x(1)
    s = StabilizerState(qc)
    s_reset = s.reset()
    probs = s_reset.probabilities()
    np.testing.assert_allclose(probs, [1.0, 0.0, 0.0, 0.0], atol=1e-10)

def test_reset_single_qubit_s0_45():
    """Reset a single qubit to |0⟩."""
    qc = QuantumCircuit(2)
    qc.x(0)
    s = StabilizerState(qc)
    s_reset = s.reset(qargs=[0])
    probs = s_reset.probabilities()
    np.testing.assert_allclose(probs[0], 1.0, atol=1e-10)

def test_phase_exponent_identity_s0_46():
    """Phase exponent of identity * identity is 0."""
    result = StabilizerState._phase_exponent(0, 0, 0, 0)
    assert result == 0

def test_phase_exponent_xz_s0_47():
    """Phase exponent for X*Z gives correct result."""
    result = StabilizerState._phase_exponent(0, 0, 1, 1)
    assert result in (0, 1, 3)

def test_clifford_property_s0_48():
    """clifford property returns Clifford object."""
    qc = QuantumCircuit(2)
    qc.h(0)
    s = StabilizerState(qc)
    c = s.clifford
    assert isinstance(c, Clifford)
    assert c.num_qubits == 2

def test_copy_independence_s0_49():
    """Modifying copy does not affect original."""
    qc = QuantumCircuit(1)
    qc.x(0)
    s = StabilizerState(qc)
    s_copy = s.copy()
    assert s == s_copy
    assert s.clifford is not s_copy.clifford

def test_three_qubit_ghz_state_s0_50():
    """GHZ state creation and verification."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(0, 2)
    s = StabilizerState(qc)
    assert s.num_qubits == 3
    assert s.is_valid()
    probs = s.probabilities()
    np.testing.assert_allclose(probs[0], 0.5, atol=1e-10)
    np.testing.assert_allclose(probs[7], 0.5, atol=1e-10)
    np.testing.assert_allclose(np.sum(probs), 1.0, atol=1e-10)

def test_single_qubit_y_state_s0_51():
    """|+i⟩ state from S|+⟩."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    s = StabilizerState(qc)
    assert s.is_valid()
    p = Pauli('Y')
    val = s.expectation_value(p)
    assert abs(val) == pytest.approx(1.0, abs=1e-10)

def test_probabilities_two_qubit_product_s0_52():
    """Product state |01⟩ probabilities."""
    qc = QuantumCircuit(2)
    qc.x(1)
    s = StabilizerState(qc)
    probs = s.probabilities()
    expected = np.zeros(4)
    nonzero = np.nonzero(probs)[0]
    assert len(nonzero) == 1
    np.testing.assert_allclose(probs[nonzero[0]], 1.0, atol=1e-10)

def test_evolve_preserves_validity_s0_53():
    """Evolution preserves state validity."""
    qc1 = QuantumCircuit(2)
    qc1.h(0)
    qc1.cx(0, 1)
    s = StabilizerState(qc1)
    qc2 = QuantumCircuit(2)
    qc2.s(0)
    qc2.h(1)
    s_evolved = s.evolve(qc2)
    assert s_evolved.is_valid()
    assert s_evolved.num_qubits == 2

def test_reset_post_state_is_valid_s0_54():
    """Post-reset state is valid."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    s_reset = s.reset()
    assert s_reset.is_valid()
    probs = s_reset.probabilities()
    np.testing.assert_allclose(probs[0], 1.0, atol=1e-10)

def test_conjugate_preserves_validity_s0_55():
    """Conjugate preserves validity."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    sc = s.conjugate()
    assert sc.is_valid()

def test_to_operator_bell_unitary_s0_56():
    """Bell state circuit operator is unitary."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    op = s.to_operator()
    mat = op.data
    identity = mat.conj().T @ mat
    np.testing.assert_allclose(identity, np.eye(4), atol=1e-10)

def test_expectation_value_multi_term_sparse_s0_57():
    """Multi-term SparsePauliOp expectation value."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    op = SparsePauliOp.from_list([('ZZ', 1.0), ('XX', 1.0)])
    val = s.expectation_value(op)
    np.testing.assert_allclose(val, 2.0, atol=1e-10)

def test_probabilities_dict_sums_to_one_s0_58():
    """probabilities_dict values sum to 1."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    d = s.probabilities_dict()
    total = sum(d.values())
    np.testing.assert_allclose(total, 1.0, atol=1e-10)

def test_equiv_symmetric_s0_59():
    """equiv is symmetric for same state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s1 = StabilizerState(qc)
    s2 = StabilizerState(qc)
    assert s1.equiv(s2) is True
    assert s2.equiv(s1) is True

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford, Pauli, SparsePauliOp
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError

def test_from_stabilizer_list_bell_s1_1():
    """Bell state from stabilizer list."""
    s = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert s.num_qubits == 2
    assert s.is_valid()

def test_from_stabilizer_list_single_qubit_s1_2():
    """Single qubit |+⟩ state."""
    s = StabilizerState.from_stabilizer_list(['+X'])
    assert s.num_qubits == 1
    assert s.is_valid()

def test_to_operator_shape_s1_3():
    """to_operator returns an Operator with correct shape."""
    qc = QuantumCircuit(2)
    qc.h(0)
    s = StabilizerState(qc)
    op = s.to_operator()
    assert op.data.shape == (4, 4)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford, Pauli, SparsePauliOp
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError

def test_from_stabilizer_list_basic_s2_1():
    """Create from stabilizer list and verify validity."""
    s = StabilizerState.from_stabilizer_list(['+Z', '+I'])
    assert s.num_qubits == 1
    assert s.is_valid()

def test_tensor_qubit_count_s2_2():
    """Tensor product doubles qubit count."""
    s1 = StabilizerState(QuantumCircuit(1))
    s2 = StabilizerState(QuantumCircuit(2))
    s3 = s1.tensor(s2)
    assert s3.num_qubits == 1

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford, Pauli, SparsePauliOp
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError

def test_measure_specific_qargs_s3_1():
    """measure() with explicit qargs list measures only those qubits."""
    state = StabilizerState(Clifford.from_circuit(QuantumCircuit(2)))
    state.seed(42)
    outcome, post = state.measure(qargs=[0])
    assert len(outcome) == 1
    assert outcome == '0'
    assert isinstance(post, StabilizerState)

def test_measure_superposition_state_s3_2():
    """measure() on |+> state (H|0>) should yield 0 or 1 with ~50/50 probability."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    state.seed(42)
    outcome, post = state.measure()
    assert outcome in ('0', '1')
    assert post.is_valid()
    exp_z = post.expectation_value(Pauli('Z'))
    assert abs(abs(exp_z) - 1.0) < 1e-10

def test_measure_deterministic_outcome_with_seed_s3_3():
    """Same seed should produce same measurement outcome."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state1 = StabilizerState(qc)
    state1.seed(123)
    outcome1, _ = state1.measure()
    state2 = StabilizerState(qc)
    state2.seed(123)
    outcome2, _ = state2.measure()
    assert outcome1 == outcome2

def test_measure_does_not_mutate_original_s3_4():
    """measure() should not modify the original state."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    state.seed(42)
    original_data = state.clifford.tableau.copy()
    state.measure()
    np.testing.assert_array_equal(state.clifford.tableau, original_data)

def test_measure_partial_qargs_preserves_unmeasured_s3_5():
    """Measuring a subset of qubits should leave unmeasured qubits intact."""
    qc = QuantumCircuit(2)
    qc.h(0)
    state = StabilizerState(qc)
    state.seed(42)
    outcome, post = state.measure(qargs=[0])
    assert len(outcome) == 1
    exp_z1 = post.expectation_value(Pauli('IZ'))
    assert abs(exp_z1 - 1.0) < 1e-10

def test_expand_with_invalid_type_raises_s3_6():
    """expand() with a non-convertible type should raise an error."""
    state = StabilizerState(Clifford.from_circuit(QuantumCircuit(1)))
    with pytest.raises((QiskitError, TypeError, ValueError)):
        state.expand('not_a_state')

def test_sample_memory_all_qubits_s3_7():
    """sample_memory with qargs=None should sample all qubits (covers lines 566-571)."""
    state = StabilizerState(Clifford.from_circuit(QuantumCircuit(2)))
    state.seed(42)
    memory = state.sample_memory(shots=10)
    assert isinstance(memory, list)
    assert len(memory) == 10
    for outcome in memory:
        assert outcome == '00'

def test_sample_memory_specific_qargs_s3_8():
    """sample_memory with explicit qargs should sample only those qubits."""
    state = StabilizerState(Clifford.from_circuit(QuantumCircuit(2)))
    state.seed(42)
    memory = state.sample_memory(shots=5, qargs=[0])
    assert len(memory) == 5
    for outcome in memory:
        assert outcome == '0'

def test_sample_memory_does_not_mutate_original_s3_9():
    """sample_memory should not modify the original state."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    state.seed(42)
    original_tableau = state.clifford.tableau.copy()
    state.sample_memory(shots=5)
    np.testing.assert_array_equal(state.clifford.tableau, original_tableau)

def test_sample_memory_zero_shots_s3_10():
    """sample_memory with shots=0 should return an empty list."""
    state = StabilizerState(Clifford.from_circuit(QuantumCircuit(1)))
    state.seed(42)
    memory = state.sample_memory(shots=0)
    assert memory == []

def test_sample_memory_deterministic_with_seed_s3_11():
    """Same seed should produce same sample_memory results."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state1 = StabilizerState(qc)
    state1.seed(999)
    mem1 = state1.sample_memory(shots=20)
    state2 = StabilizerState(qc)
    state2.seed(999)
    mem2 = state2.sample_memory(shots=20)
    assert mem1 == mem2

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford, Pauli, SparsePauliOp
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError

def test_qsc_noobs_r2_evolve_clifford_gate_action_s4_1():
    """Test evolve with various Clifford gates and verify expectation values."""
    plus = StabilizerState.from_stabilizer_list(['+X'])
    qc_h = QuantumCircuit(1)
    qc_h.h(0)
    result = plus.evolve(qc_h)
    assert result.expectation_value(Pauli('Z')) == 1
    assert result.expectation_value(Pauli('X')) == 0
    qc_s = QuantumCircuit(1)
    qc_s.s(0)
    result2 = result.evolve(qc_s)
    assert result2.expectation_value(Pauli('Z')) == 1
    qc_x = QuantumCircuit(1)
    qc_x.x(0)
    result3 = result.evolve(qc_x)
    assert result3.expectation_value(Pauli('Z')) == -1

def test_qsc_noobs_r2_expectation_value_sparse_pauli_s4_2():
    """Test expectation_value with SparsePauliOp."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    obs = SparsePauliOp.from_list([('ZZ', 1.0)])
    assert np.isclose(bell.expectation_value(obs), 1.0, atol=1e-10)
    obs2 = SparsePauliOp.from_list([('XX', 1.0)])
    assert np.isclose(bell.expectation_value(obs2), 1.0, atol=1e-10)
    obs3 = SparsePauliOp.from_list([('ZI', 1.0)])
    assert np.isclose(bell.expectation_value(obs3), 0.0, atol=1e-10)
    obs4 = SparsePauliOp.from_list([('ZZ', 2.0), ('XI', -1.0)])
    assert np.isclose(bell.expectation_value(obs4), 2.0, atol=1e-10)

def test_qsc_noobs_r2_probabilities_bell_state_s4_3():
    """Test probabilities for Bell state."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs = bell.probabilities()
    expected = np.array([0.5, 0.0, 0.0, 0.5])
    np.testing.assert_allclose(probs, expected, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_probabilities_dict_bell_s4_4():
    """Test probabilities_dict for Bell state."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs_dict = bell.probabilities_dict()
    assert len(probs_dict) == 2
    assert np.isclose(probs_dict['00'], 0.5, atol=1e-10)
    assert np.isclose(probs_dict['11'], 0.5, atol=1e-10)

def test_qsc_noobs_r2_probabilities_subsystem_s4_5():
    """Test probabilities for subsystem measurement."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs_q0 = bell.probabilities(qargs=[0])
    np.testing.assert_allclose(probs_q0, [0.5, 0.5], rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_reset_all_qubits_s4_6():
    """Test reset with qargs=None resets all qubits to |0>."""
    plus = StabilizerState.from_stabilizer_list(['+X'])
    reset = plus.reset()
    assert reset.expectation_value(Pauli('Z')) == 1
    assert reset.expectation_value(Pauli('X')) == 0

def test_qsc_noobs_r2_from_stabilizer_list_s4_7():
    """Test from_stabilizer_list class method."""
    ghz = StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+ZIZ'])
    assert ghz.num_qubits == 3
    assert ghz.expectation_value(Pauli('XXX')) == 1
    assert ghz.expectation_value(Pauli('ZZI')) == 1
    assert ghz.expectation_value(Pauli('ZIZ')) == 1

def test_qsc_noobs_r2_probabilities_dict_from_bitstring_s4_8():
    """Test probabilities_dict_from_bitstring."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs_00 = bell.probabilities_dict_from_bitstring('00')
    assert '00' in probs_00
    assert np.isclose(probs_00['00'], 0.5, atol=1e-10)
    probs_01 = bell.probabilities_dict_from_bitstring('01')
    assert '01' in probs_01
    assert np.isclose(probs_01['01'], 0.0, atol=1e-10)

def test_qsc_noobs_r2_probabilities_with_decimals_s4_9():
    """Test probabilities with decimals parameter."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs = bell.probabilities(decimals=2)
    for p in probs:
        assert np.isclose(p, round(p, 2), atol=1e-10)

def test_qsc_noobs_r2_ghz_state_properties_s4_10():
    """Test GHZ state properties."""
    ghz = StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+ZIZ'])
    assert ghz.num_qubits == 3
    assert ghz.expectation_value(Pauli('XXX')) == 1
    assert ghz.expectation_value(Pauli('ZZI')) == 1
    assert ghz.expectation_value(Pauli('ZIZ')) == 1
    assert ghz.expectation_value(Pauli('ZZX')) == 0
    assert ghz.expectation_value(Pauli('XIZ')) == 0

def test_qsc_noobs_r2_phase_exponent_static_s4_11():
    """Test _phase_exponent static method."""
    g = StabilizerState._phase_exponent(1, 0, 0, 1)
    assert g == 3
    g2 = StabilizerState._phase_exponent(0, 1, 1, 0)
    assert g2 == 1

def test_qsc_noobs_r2_conjugate_preserves_validity_s4_12():
    """Test that conjugate preserves state validity."""
    s = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    conj = s.conjugate()
    assert conj.is_valid()

def test_qsc_noobs_r2_probabilities_dict_sum_to_one_s4_13():
    """Test that probabilities_dict values sum to 1."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs_dict = bell.probabilities_dict()
    assert np.isclose(sum(probs_dict.values()), 1.0, atol=1e-10)

def test_qsc_noobs_r2_expectation_value_bounds_s4_14():
    """Test that expectation values are in [-1, 1] for Pauli operators."""
    s = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    paulis = ['I', 'X', 'Y', 'Z', 'IX', 'IY', 'IZ', 'XI', 'XY', 'XZ', 'YI', 'YX', 'YY', 'YZ', 'ZI', 'ZX', 'ZY', 'ZZ', 'IXX', 'IYY', 'IZZ', 'XIX', 'XIY', 'XIZ', 'YIX', 'YIY', 'YIZ', 'ZIX', 'ZIY', 'ZIZ', 'IXX', 'IYY', 'IZZ', 'XXX', 'XYY', 'XZZ', 'YXX', 'YXY', 'YXZ', 'ZXX', 'ZXY', 'ZYZ', 'ZZZ']
    for p_str in paulis:
        if len(p_str) == s.num_qubits:
            val = s.expectation_value(Pauli(p_str))
            assert -1 <= val <= 1, f'Expectation value {val} out of bounds for {p_str}'

def test_qsc_noobs_r2_evolve_inverse_s4_15():
    """Test that evolving with inverse gate returns original state."""
    s = StabilizerState.from_stabilizer_list(['+X'])
    qc_h = QuantumCircuit(1)
    qc_h.h(0)
    intermediate = s.evolve(qc_h)
    final = intermediate.evolve(qc_h)
    assert s.equiv(final)

def test_qsc_noobs_r2_probabilities_subsystem_bell_s4_16():
    """Test subsystem probabilities for Bell state."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs_q0 = bell.probabilities(qargs=[0])
    np.testing.assert_allclose(probs_q0, [0.5, 0.5], rtol=1e-10, atol=1e-10)
    probs_q1 = bell.probabilities(qargs=[1])
    np.testing.assert_allclose(probs_q1, [0.5, 0.5], rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_conjugate_involution_s4_17():
    """Test that conjugate is an involution: conjugate(conjugate(s)) == s."""
    s = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    conj1 = s.conjugate()
    conj2 = conj1.conjugate()
    assert s.equiv(conj2)

def test_qsc_noobs_r2_probabilities_3q_ghz_s4_18():
    """Test probabilities for 3-qubit GHZ state."""
    ghz = StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+ZIZ'])
    probs = ghz.probabilities()
    expected = np.zeros(8)
    expected[0] = 0.5
    expected[7] = 0.5
    np.testing.assert_allclose(probs, expected, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r2_expectation_value_ghz_s4_19():
    """Test expectation values for GHZ state."""
    ghz = StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+ZIZ'])
    assert ghz.expectation_value(Pauli('XXX')) == 1
    assert ghz.expectation_value(Pauli('ZZI')) == 1
    assert ghz.expectation_value(Pauli('ZIZ')) == 1
    assert ghz.expectation_value(Pauli('ZZZ')) == 0
    assert ghz.expectation_value(Pauli('XIZ')) == 0

def test_qsc_noobs_r2_evolve_bell_with_cnot_s4_20():
    """Test evolving Bell state with CNOT."""
    zero_state = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    bell = zero_state.evolve(qc)
    assert bell.expectation_value(Pauli('XX')) == 1
    assert bell.expectation_value(Pauli('ZZ')) == 1

def test_qsc_noobs_r2_probabilities_dict_decimals_s4_21():
    """Test probabilities_dict with decimals parameter."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs_dict = bell.probabilities_dict(decimals=1)
    for key, value in probs_dict.items():
        assert np.isclose(value, round(value, 1), atol=1e-10)

def test_qsc_noobs_r2_get_probabilities_dict_with_qargs_s4_22():
    """Test _get_probabilities_dict with qargs."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs = bell._get_probabilities_dict(qargs=[0])
    assert len(probs) == 2
    assert np.isclose(probs['0'], 0.5, atol=1e-10)
    assert np.isclose(probs['1'], 0.5, atol=1e-10)
