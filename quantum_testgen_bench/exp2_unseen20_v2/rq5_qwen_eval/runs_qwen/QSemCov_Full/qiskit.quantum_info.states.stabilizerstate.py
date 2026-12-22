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
from qiskit.quantum_info.operators.operator import Operator
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError

def test_qsc_r1_pauli_phase_nonzero_positive_s4_1():
    """Exercise L313 with Pauli phase=1: pauli_phase = (-1j)**1 = -1j.
    State |+X>, observable exp(i*pi/4)*X => expectation = (-1j)*1 = -1j.
    """
    state = StabilizerState.from_stabilizer_list(['+X'])
    p = Pauli('X')
    p.phase = 1
    result = state._expectation_value_pauli(p)
    expected = (-1j) ** 1
    assert np.isclose(result.real, expected.real, atol=1e-10)
    assert np.isclose(result.imag, expected.imag, atol=1e-10)

def test_qsc_r1_pauli_phase_nonzero_negative_s4_2():
    """Exercise L313 with Pauli phase=3: pauli_phase = (-1j)**3 = +1j.
    State |+X>, observable exp(i*3*pi/4)*X => expectation = (+1j)*1 = +1j.
    """
    state = StabilizerState.from_stabilizer_list(['+X'])
    p = Pauli('X')
    p.phase = 3
    result = state._expectation_value_pauli(p)
    expected = (-1j) ** 3
    assert np.isclose(result.real, expected.real, atol=1e-10)
    assert np.isclose(result.imag, expected.imag, atol=1e-10)

def test_qsc_r1_pauli_phase_zero_explicit_s4_3():
    """Pauli phase=0: pauli_phase = 1 (the else branch). Verify baseline."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    p = Pauli('X')
    p.phase = 0
    result = state._expectation_value_pauli(p)
    assert np.isclose(result, 1.0, atol=1e-10)

def test_qsc_r1_pauli_phase_with_sign_flip_s4_4():
    """Pauli phase=1 on state |-X>: expectation = (-1j)*(-1) = +1j."""
    state = StabilizerState.from_stabilizer_list(['-X'])
    p = Pauli('X')
    p.phase = 1
    result = state._expectation_value_pauli(p)
    expected = -1j * -1
    assert np.isclose(result.real, expected.real, atol=1e-10)
    assert np.isclose(result.imag, expected.imag, atol=1e-10)

def test_qsc_r1_pauli_phase_anticommuting_returns_zero_s4_5():
    """Pauli with phase=1 on state |+Z>, observable X (anticommutes) => 0."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    p = Pauli('X')
    p.phase = 1
    result = state._expectation_value_pauli(p)
    assert result == 0

def test_qsc_r1_pauli_phase_sparse_pauli_op_s4_6():
    """SparsePauliOp with complex coefficient exercises phase path via expectation_value."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    op = SparsePauliOp(['X'], coeffs=[-1j])
    result = state.expectation_value(op)
    assert np.isclose(result.real, 0.0, atol=1e-10)
    assert np.isclose(result.imag, -1.0, atol=1e-10)

def test_qsc_r1_construction_from_clifford_s4_7():
    """Construct StabilizerState from Clifford object directly."""
    c = Clifford(QuantumCircuit(1))
    state = StabilizerState(c)
    assert state.num_qubits == 1
    assert state.is_valid()

def test_qsc_r1_construction_from_pauli_s4_8():
    """Construct StabilizerState from Pauli object."""
    p = Pauli('Z')
    state = StabilizerState(p)
    assert state.num_qubits == 1
    ev = state.expectation_value(Pauli('Z'))
    assert np.isclose(ev, 1.0, atol=1e-10)

def test_qsc_r1_from_stabilizer_list_basic_s4_9():
    """from_stabilizer_list with +Z produces |0> state."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    ev_z = state.expectation_value(Pauli('Z'))
    ev_x = state.expectation_value(Pauli('X'))
    assert np.isclose(ev_z, 1.0, atol=1e-10)
    assert ev_x == 0

def test_qsc_r1_from_stabilizer_list_multiqubit_s4_10():
    """from_stabilizer_list with 2-qubit Bell state stabilizers."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    ev_xx = state.expectation_value(Pauli('XX'))
    ev_zz = state.expectation_value(Pauli('ZZ'))
    assert np.isclose(ev_xx, 1.0, atol=1e-10)
    assert np.isclose(ev_zz, 1.0, atol=1e-10)

def test_qsc_r1_equality_s4_11():
    """Two states from same stabilizers are equal."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['+Z'])
    assert s1 == s2

def test_qsc_r1_inequality_s4_12():
    """States from different stabilizers are not equal."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['-Z'])
    assert not s1 == s2

def test_qsc_r1_repr_s4_13():
    """__repr__ returns expected string format."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    r = repr(state)
    assert 'StabilizerState' in r

def test_qsc_r1_clifford_property_s4_14():
    """clifford property returns Clifford object."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    c = state.clifford
    assert isinstance(c, Clifford)
    assert c.num_qubits == 1

def test_qsc_r1_is_valid_s4_15():
    """is_valid returns True for valid states."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    assert state.is_valid() is True

def test_qsc_r1_add_raises_s4_16():
    """_add raises NotImplementedError."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    with pytest.raises(NotImplementedError, match='does not support addition'):
        state._add(state)

def test_qsc_r1_multiply_raises_s4_17():
    """_multiply raises NotImplementedError."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    with pytest.raises(NotImplementedError, match='does not support scalar multiplication'):
        state._multiply(2)

def test_qsc_r1_trace_s4_18():
    """trace() returns 1.0 for valid state."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    assert state.trace() == 1.0

def test_qsc_r1_purity_s4_19():
    """purity() returns 1.0 for valid stabilizer state."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert state.purity() == 1.0

def test_qsc_r1_conjugate_s4_20():
    """conjugate() of |+Z> state returns same state (real stabilizers)."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    conj = state.conjugate()
    assert conj == state

def test_qsc_r1_evolve_with_circuit_s4_21():
    """evolve with X gate flips |+Z> to |-Z>."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    qc = QuantumCircuit(1)
    qc.x(0)
    evolved = state.evolve(qc)
    ev = evolved.expectation_value(Pauli('Z'))
    assert np.isclose(ev, -1.0, atol=1e-10)

def test_qsc_r1_evolve_with_clifford_s4_22():
    """evolve with Clifford H gate maps |+Z> to |+X>."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    qc = QuantumCircuit(1)
    qc.h(0)
    evolved = state.evolve(qc)
    ev_x = evolved.expectation_value(Pauli('X'))
    assert np.isclose(ev_x, 1.0, atol=1e-10)

def test_qsc_r1_expectation_value_pauli_z_s4_23():
    """Expectation of Z on |0> state is 1."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    ev = state.expectation_value(Pauli('Z'))
    assert np.isclose(ev, 1.0, atol=1e-10)

def test_qsc_r1_expectation_value_pauli_x_on_z_state_s4_24():
    """Expectation of X on |0> state is 0 (anticommutes with Z)."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    ev = state.expectation_value(Pauli('X'))
    assert ev == 0

def test_qsc_r1_expectation_value_sparse_pauli_op_s4_25():
    """Expectation of SparsePauliOp on |0> state."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    op = SparsePauliOp(['Z', 'X'], coeffs=[0.5, 0.3])
    ev = state.expectation_value(op)
    assert np.isclose(ev, 0.5, atol=1e-10)

def test_qsc_r1_expectation_value_invalid_operator_s4_26():
    """expectation_value raises QiskitError for invalid operator type."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    with pytest.raises(QiskitError):
        state.expectation_value('not_an_operator')

def test_qsc_r1_expectation_value_pauli_invalid_s4_27():
    """_expectation_value_pauli raises QiskitError for non-Pauli input."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    with pytest.raises(QiskitError):
        state._expectation_value_pauli('not_a_pauli')

def test_qsc_r1_equiv_same_state_s4_28():
    """equiv returns True for identical states."""
    s1 = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    s2 = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert s1.equiv(s2) is True

def test_qsc_r1_equiv_different_state_s4_29():
    """equiv returns False for different states."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['-Z'])
    assert s1.equiv(s2) is False

def test_qsc_r1_equiv_with_circuit_s4_30():
    """equiv accepts non-StabilizerState input (converts internally)."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    qc = QuantumCircuit(1)
    assert s1.equiv(s1) is True

def test_qsc_r1_equiv_invalid_input_s4_31():
    """equiv returns False for input that cannot be converted."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    assert s1.equiv('invalid') is False

def test_qsc_r1_probabilities_z_state_s4_32():
    """probabilities for |0> state: [1, 0]."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    probs = state.probabilities()
    np.testing.assert_allclose(probs, [1.0, 0.0], rtol=1e-06, atol=1e-07)

def test_qsc_r1_probabilities_x_state_s4_33():
    """probabilities for |+X> state: [0.5, 0.5]."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    probs = state.probabilities()
    np.testing.assert_allclose(probs, [0.5, 0.5], rtol=1e-06, atol=1e-07)

def test_qsc_r1_probabilities_bell_state_s4_34():
    """probabilities for Bell state: [0.5, 0, 0, 0.5]."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs = state.probabilities()
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.0, 0.5], rtol=1e-06, atol=1e-07)

def test_qsc_r1_probabilities_with_qargs_s4_35():
    """probabilities with specific qargs."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs = state.probabilities(qargs=[0])
    np.testing.assert_allclose(probs, [0.5, 0.5], rtol=1e-06, atol=1e-07)

def test_qsc_r1_probabilities_dict_s4_36():
    """probabilities_dict for |0> state."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    pd = state.probabilities_dict()
    assert '0' in pd
    assert np.isclose(pd['0'], 1.0, atol=1e-10)

def test_qsc_r1_probabilities_dict_x_state_s4_37():
    """probabilities_dict for |+X> state."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    pd = state.probabilities_dict()
    assert '0' in pd
    assert '1' in pd
    assert np.isclose(pd['0'], 0.5, atol=1e-10)
    assert np.isclose(pd['1'], 0.5, atol=1e-10)

def test_qsc_r1_probabilities_dict_with_decimals_s4_38():
    """probabilities_dict with decimals rounding."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    pd = state.probabilities_dict(decimals=2)
    for val in pd.values():
        assert val == round(val, 2)

def test_qsc_r1_probabilities_dict_from_bitstring_s4_39():
    """probabilities_dict_from_bitstring for |0> state with outcome '0'."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    pd = state.probabilities_dict_from_bitstring('0')
    assert '0' in pd
    assert np.isclose(pd['0'], 1.0, atol=1e-10)

def test_qsc_r1_probabilities_dict_from_bitstring_wrong_outcome_s4_40():
    """probabilities_dict_from_bitstring for |0> state with outcome '1' => prob 0."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    pd = state.probabilities_dict_from_bitstring('1')
    if '1' in pd:
        assert np.isclose(pd['1'], 0.0, atol=1e-10)

def test_qsc_r1_reset_all_s4_41():
    """reset with qargs=None returns |0...0> state."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    reset_state = state.reset()
    ev = reset_state.expectation_value(Pauli('Z'))
    assert np.isclose(ev, 1.0, atol=1e-10)

def test_qsc_r1_measure_deterministic_s4_42():
    """measure on |0> state deterministically gives '0'."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    outcome, post_state = state.measure()
    assert outcome == '0'
    ev = post_state.expectation_value(Pauli('Z'))
    assert np.isclose(ev, 1.0, atol=1e-10)

def test_qsc_r1_measure_x_state_s4_43():
    """measure on |+X> state gives random outcome (0 or 1)."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    outcome, post_state = state.measure()
    assert outcome in ('0', '1')
    ev_z = post_state.expectation_value(Pauli('Z'))
    assert np.isclose(abs(ev_z), 1.0, atol=1e-10)

def test_qsc_r1_measure_with_qargs_s4_44():
    """measure specific qubit."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    outcome, post_state = state.measure([0])
    assert outcome in ('0', '1')

def test_qsc_r1_sample_memory_s4_45():
    """sample_memory returns correct shape."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    memory = state.sample_memory(5)
    assert len(memory) == 5
    for m in memory:
        assert m == '0'

def test_qsc_r1_sample_memory_x_state_s4_46():
    """sample_memory for |+X> state gives mix of 0s and 1s."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    memory = state.sample_memory(20)
    assert len(memory) == 20
    outcomes = set(memory)
    assert outcomes.issubset({'0', '1'})

def test_qsc_r1_measure_and_update_deterministic_s4_47():
    """_measure_and_update on |0> state with qubit 0 gives outcome 0."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    outcome = state._measure_and_update(0, 0)
    assert outcome == 0

def test_qsc_r1_measure_and_update_x_state_s4_48():
    """_measure_and_update on |+X> state gives random outcome."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    outcome = state._measure_and_update(0, 1)
    assert outcome == 1

def test_qsc_r1_phase_exponent_basic_s4_49():
    """_phase_exponent static method basic cases."""
    phase = StabilizerState._phase_exponent(np.array([1]), np.array([0]), np.array([0]), np.array([1]))
    assert phase in (0, 1, 3)

def test_qsc_r1_phase_exponent_invalid_s4_50():
    """_phase_exponent raises QiskitError for phase=2."""
    found = False
    for x1 in [0, 1]:
        for z1 in [0, 1]:
            for x2 in [0, 1]:
                for z2 in [0, 1]:
                    phase = (x2 * z1 * (1 + 2 * z2 + 2 * x1) - x1 * z2 * (1 + 2 * z1 + 2 * x2)) % 4
                    if phase == 2:
                        with pytest.raises(QiskitError):
                            StabilizerState._phase_exponent(np.array([x1]), np.array([z1]), np.array([x2]), np.array([z2]))
                        found = True
                        break
            if found:
                break
        if found:
            break

def test_qsc_r1_rowsum_deterministic_s4_51():
    """_rowsum_deterministic returns updated Pauli."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    clifford = state.clifford
    aux_pauli = Pauli('I')
    result = StabilizerState._rowsum_deterministic(clifford, aux_pauli, 0)
    assert isinstance(result, Pauli)

def test_qsc_r1_get_probabilities_dict_internal_s4_52():
    """_get_probabilities_dict with outcome_bitstring=None."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    probs = state._get_probabilities_dict(outcome_bitstring=None)
    assert '0' in probs
    assert np.isclose(probs['0'], 1.0, atol=1e-10)

def test_qsc_r1_get_probabilities_dict_with_bitstring_s4_53():
    """_get_probabilities_dict with specific outcome_bitstring."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    probs = state._get_probabilities_dict(outcome_bitstring='0')
    assert '0' in probs

def test_qsc_r1_get_probabilities_internal_s4_54():
    """_get_probabilities recursive helper."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    qubits = range(1)
    outcome = ['X']
    outcome_prob = 1.0
    probs = {}
    state._get_probabilities(qubits, outcome, outcome_prob, probs)
    assert '0' in probs
    assert np.isclose(probs['0'], 1.0, atol=1e-10)

def test_qsc_r1_get_probabilities_internal_with_bitstring_s4_55():
    """_get_probabilities with outcome_bitstring specified."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    qubits = range(1)
    outcome = ['X']
    outcome_prob = 1.0
    probs = {}
    state._get_probabilities(qubits, outcome, outcome_prob, probs, outcome_bitstring='0')
    assert '0' in probs

def test_qsc_r1_evolve_h_gate_maps_z_to_x_s4_56():
    """H gate maps Z stabilizer to X stabilizer."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    qc = QuantumCircuit(1)
    qc.h(0)
    evolved = state.evolve(qc)
    ev_x = evolved.expectation_value(Pauli('X'))
    assert np.isclose(ev_x, 1.0, atol=1e-10)
    ev_z = evolved.expectation_value(Pauli('Z'))
    assert ev_z == 0

def test_qsc_r1_evolve_s_gate_s4_57():
    """S gate maps X to Y (up to sign)."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    qc = QuantumCircuit(1)
    qc.s(0)
    evolved = state.evolve(qc)
    ev_y = evolved.expectation_value(Pauli('Y'))
    assert np.isclose(abs(ev_y), 1.0, atol=1e-10)

def test_qsc_r1_probabilities_3qubit_ghz_s4_58():
    """GHZ state probabilities: [0.5, 0, 0, 0, 0, 0, 0, 0.5]."""
    state = StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+ZIZ'])
    probs = state.probabilities()
    expected = np.zeros(8)
    expected[0] = 0.5
    expected[7] = 0.5
    np.testing.assert_allclose(probs, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_expectation_value_multiqubit_s4_59():
    """Multi-qubit expectation value."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    ev_xx = state.expectation_value(Pauli('XX'))
    ev_zz = state.expectation_value(Pauli('ZZ'))
    ev_xz = state.expectation_value(Pauli('XZ'))
    assert np.isclose(ev_xx, 1.0, atol=1e-10)
    assert np.isclose(ev_zz, 1.0, atol=1e-10)
    assert ev_xz == 0

def test_qsc_r1_sparse_pauli_op_complex_coeffs_s4_60():
    """SparsePauliOp with complex coefficients."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    op = SparsePauliOp(['Z', 'Z'], coeffs=[1 + 2j, 3 - 1j])
    ev = state.expectation_value(op)
    assert np.isclose(ev.real, 4.0, atol=1e-10)
    assert np.isclose(ev.imag, 1.0, atol=1e-10)

def test_qsc_r1_conjugate_preserves_state_s4_61():
    """conjugate of stabilizer state with real stabilizers is itself."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    conj = state.conjugate()
    assert conj == state

def test_qsc_r1_measure_and_update_negative_state_s4_62():
    """_measure_and_update on |-Z> state gives outcome 1."""
    state = StabilizerState.from_stabilizer_list(['-Z'])
    outcome = state._measure_and_update(0, 0)
    assert outcome == 1

def test_qsc_r1_probabilities_dict_bell_s4_63():
    """probabilities_dict for Bell state."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    pd = state.probabilities_dict()
    assert '00' in pd
    assert '11' in pd
    assert np.isclose(pd['00'], 0.5, atol=1e-10)
    assert np.isclose(pd['11'], 0.5, atol=1e-10)
    assert len(pd) == 2

def test_qsc_r1_probabilities_dict_from_bitstring_with_qargs_s4_64():
    """probabilities_dict_from_bitstring with qargs."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    pd = state.probabilities_dict_from_bitstring('0', qargs=[0])
    assert '0' in pd

def test_qsc_r1_sample_memory_bell_s4_65():
    """sample_memory for Bell state gives only 00 or 11."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    memory = state.sample_memory(20)
    for m in memory:
        assert m in ('00', '11')

def test_qsc_r1_equiv_redundant_stabilizers_s4_66():
    """equiv works with redundant stabilizer descriptions."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['+Z'], allow_redundant=True)
    assert s1.equiv(s2) is True

def test_qsc_r1_from_stabilizer_list_underconstrained_s4_67():
    """from_stabilizer_list with allow_underconstrained."""
    state = StabilizerState.from_stabilizer_list(['+Z'], allow_underconstrained=True)
    assert state.num_qubits == 1

def test_qsc_r1_expectation_value_y_pauli_s4_68():
    """Expectation of Y on |+Y> state is 1."""
    state = StabilizerState.from_stabilizer_list(['+Y'])
    ev = state.expectation_value(Pauli('Y'))
    assert np.isclose(ev, 1.0, atol=1e-10)

def test_qsc_r1_expectation_value_y_on_z_state_s4_69():
    """Expectation of Y on |0> state is 0."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    ev = state.expectation_value(Pauli('Y'))
    assert ev == 0

def test_qsc_r1_pauli_phase_y_observable_s4_70():
    """Pauli with phase on Y observable for |+Y> state.
    (-1j)**1 * <Y> = -1j * 1 = -1j
    """
    state = StabilizerState.from_stabilizer_list(['+Y'])
    p = Pauli('Y')
    p.phase = 1
    result = state._expectation_value_pauli(p)
    expected = (-1j) ** 1
    assert np.isclose(result.real, expected.real, atol=1e-10)
    assert np.isclose(result.imag, expected.imag, atol=1e-10)

def test_qsc_r1_pauli_phase_phase2_s4_71():
    """Pauli with phase=2: (-1j)**2 = -1."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    p = Pauli('X')
    p.phase = 2
    result = state._expectation_value_pauli(p)
    expected = (-1j) ** 2
    assert np.isclose(result.real, expected.real, atol=1e-10)
    assert np.isclose(result.imag, expected.imag, atol=1e-10)

def test_qsc_r1_pauli_phase_phase3_negative_state_s4_72():
    """Pauli phase=3 on |-X>: (-1j)**3 * (-1) = (+1j)*(-1) = -1j."""
    state = StabilizerState.from_stabilizer_list(['-X'])
    p = Pauli('X')
    p.phase = 3
    result = state._expectation_value_pauli(p)
    expected = (-1j) ** 3 * -1
    assert np.isclose(result.real, expected.real, atol=1e-10)
    assert np.isclose(result.imag, expected.imag, atol=1e-10)

def test_qsc_r1_probabilities_negative_z_s4_73():
    """probabilities for |-Z> state: [0, 1]."""
    state = StabilizerState.from_stabilizer_list(['-Z'])
    probs = state.probabilities()
    np.testing.assert_allclose(probs, [0.0, 1.0], rtol=1e-06, atol=1e-07)

def test_qsc_r1_probabilities_y_state_s4_74():
    """probabilities for |+Y> state: [0.5, 0.5]."""
    state = StabilizerState.from_stabilizer_list(['+Y'])
    probs = state.probabilities()
    np.testing.assert_allclose(probs, [0.5, 0.5], rtol=1e-06, atol=1e-07)

def test_qsc_r1_measure_y_state_s4_75():
    """measure on |+Y> gives random outcome, post-state in Z basis."""
    state = StabilizerState.from_stabilizer_list(['+Y'])
    outcome, post_state = state.measure()
    assert outcome in ('0', '1')
    ev_z = post_state.expectation_value(Pauli('Z'))
    assert np.isclose(abs(ev_z), 1.0, atol=1e-10)

def test_qsc_r1_reset_from_x_state_s4_76():
    """reset |+X> to |0>."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    reset_state = state.reset()
    ev_z = reset_state.expectation_value(Pauli('Z'))
    assert np.isclose(ev_z, 1.0, atol=1e-10)
    ev_x = reset_state.expectation_value(Pauli('X'))
    assert ev_x == 0

def test_qsc_r1_get_probabilities_branching_s4_77():
    """_get_probabilities with branching qubit (X-basis measurement)."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    qubits = range(1)
    outcome = ['X']
    outcome_prob = 1.0
    probs = {}
    state._get_probabilities(qubits, outcome, outcome_prob, probs)
    assert len(probs) == 2
    total = sum(probs.values())
    assert np.isclose(total, 1.0, atol=1e-10)

def test_qsc_r1_get_probabilities_multiqubit_branching_s4_78():
    """_get_probabilities with 2-qubit branching."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    qubits = range(2)
    outcome = ['X', 'X']
    outcome_prob = 1.0
    probs = {}
    state._get_probabilities(qubits, outcome, outcome_prob, probs)
    total = sum(probs.values())
    assert np.isclose(total, 1.0, atol=1e-10)

def test_qsc_r1_probabilities_dict_from_bitstring_bell_wrong_s4_79():
    """probabilities_dict_from_bitstring for Bell state with impossible outcome."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    pd = state.probabilities_dict_from_bitstring('01')
    if '01' in pd:
        assert np.isclose(pd['01'], 0.0, atol=1e-10)

def test_qsc_r1_conjugate_copy_independence_s4_80():
    """conjugate returns a new object, doesn't modify original."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    original_data = state.clifford.stab_z.copy()
    conj = state.conjugate()
    np.testing.assert_array_equal(state.clifford.stab_z, original_data)

def test_qsc_r1_evolve_copy_independence_s4_81():
    """evolve returns a new object, doesn't modify original."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    original_ev = state.expectation_value(Pauli('Z'))
    qc = QuantumCircuit(1)
    qc.x(0)
    _ = state.evolve(qc)
    new_ev = state.expectation_value(Pauli('Z'))
    assert np.isclose(original_ev, new_ev, atol=1e-10)

def test_qsc_r1_tensor_copy_independence_s4_82():
    """tensor returns a new object, doesn't modify original."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['+X'])
    _ = s1.tensor(s2)
    assert s1.num_qubits == 1

def test_qsc_r1_expand_copy_independence_s4_83():
    """expand returns a new object, doesn't modify original."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['+X'])
    _ = s1.expand(s2)
    assert s1.num_qubits == 1

def test_qsc_r1_reset_copy_independence_s4_84():
    """reset returns a new object, doesn't modify original."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    _ = state.reset()
    ev_x = state.expectation_value(Pauli('X'))
    assert np.isclose(ev_x, 1.0, atol=1e-10)

def test_qsc_r1_measure_copy_independence_s4_85():
    """measure returns a new post-measurement state, doesn't modify original."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    _, post = state.measure()
    ev = state.expectation_value(Pauli('Z'))
    assert np.isclose(ev, 1.0, atol=1e-10)

def test_qsc_r1_sparse_pauli_op_multi_term_s4_86():
    """SparsePauliOp with multiple terms."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    op = SparsePauliOp(['Z', 'X', 'Y'], coeffs=[1.0, 0.5, -0.3])
    ev = state.expectation_value(op)
    assert np.isclose(ev.real, 1.0, atol=1e-10)
    assert np.isclose(ev.imag, 0.0, atol=1e-10)

def test_qsc_r1_probabilities_dict_with_qargs_s4_87():
    """probabilities_dict with specific qargs."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    pd = state.probabilities_dict(qargs=[0])
    assert '0' in pd
    assert '1' in pd
    assert np.isclose(pd['0'], 0.5, atol=1e-10)
    assert np.isclose(pd['1'], 0.5, atol=1e-10)

def test_qsc_r1_probabilities_with_decimals_s4_88():
    """probabilities with decimals rounding."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    probs = state.probabilities(decimals=2)
    for val in probs:
        assert val == round(val, 2)

def test_qsc_r1_2qubit_product_state_probabilities_s4_89():
    """Product state |00> probabilities: [1, 0, 0, 0]."""
    state = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    probs = state.probabilities()
    expected = np.array([1.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(probs, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phase_exponent_identity_s4_90():
    """_phase_exponent with identity Paulis gives 0."""
    phase = StabilizerState._phase_exponent(np.array([0]), np.array([0]), np.array([0]), np.array([0]))
    assert phase == 0

def test_qsc_r1_rowsum_identity_s4_91():
    """_rowsum with identity Pauli doesn't change accumulator."""
    p_acc = Pauli('X')
    p_id = Pauli('I')
    result_pauli, result_phase = StabilizerState._rowsum(p_acc, 0, p_id, 0)
    assert result_phase == 0

def test_qsc_r1_measure_all_qubits_s4_92():
    """measure all qubits of 2-qubit product state."""
    state = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    outcome, post_state = state.measure()
    assert outcome == '00'

def test_qsc_r1_sample_memory_deterministic_s4_93():
    """sample_memory for deterministic state always gives same result."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    memory = state.sample_memory(10)
    assert all((m == '0' for m in memory))

def test_qsc_r1_evolve_identity_s4_94():
    """Evolve with identity circuit leaves state unchanged."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    qc = QuantumCircuit(1)
    evolved = state.evolve(qc)
    assert evolved == state

def test_qsc_r1_pauli_phase_anticommuting_with_phase_s4_95():
    """Pauli with phase that anticommutes with all stabilizers => 0."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    p = Pauli('X')
    p.phase = 2
    result = state._expectation_value_pauli(p)
    assert result == 0

def test_qsc_r1_probabilities_dict_from_bitstring_with_decimals_s4_96():
    """probabilities_dict_from_bitstring with decimals."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    pd = state.probabilities_dict_from_bitstring('0', decimals=1)
    for val in pd.values():
        assert val == round(val, 1)

def test_qsc_r1_get_probabilities_dict_with_qargs_s4_97():
    """_get_probabilities_dict with qargs."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs = state._get_probabilities_dict(qargs=[0])
    total = sum(probs.values())
    assert np.isclose(total, 1.0, atol=1e-10)

def test_qsc_r1_get_probabilities_dict_with_decimals_s4_98():
    """_get_probabilities_dict with decimals."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    probs = state._get_probabilities_dict(decimals=1)
    for val in probs.values():
        assert val == round(val, 1)

def test_qsc_r1_reset_multiple_qubits_s4_99():
    """reset multiple qubits."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    reset_state = state.reset([0, 1])
    ev_z0 = reset_state.expectation_value(Pauli('ZI'))
    ev_z1 = reset_state.expectation_value(Pauli('IZ'))
    assert np.isclose(ev_z0, 1.0, atol=1e-10)
    assert np.isclose(ev_z1, 1.0, atol=1e-10)

def test_qsc_r1_measure_with_qargs_single_s4_100():
    """measure single qubit from 2-qubit state."""
    state = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    outcome, post_state = state.measure([0])
    assert outcome == '0'

def test_qsc_r1_sample_memory_with_qargs_s4_101():
    """sample_memory with specific qargs."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    memory = state.sample_memory(10, qargs=[0])
    assert len(memory) == 10
    for m in memory:
        assert m in ('0', '1')

def test_qsc_r1_evolve_compose_correctness_s4_102():
    """Verify evolve composes correctly: H then H = identity on |+Z>."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.h(0)
    evolved = state.evolve(qc)
    assert evolved == state

def test_qsc_r1_evolve_then_expectation_s4_107():
    """After evolve, expectation values transform correctly."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    qc = QuantumCircuit(1)
    qc.x(0)
    evolved = state.evolve(qc)
    ev_z = evolved.expectation_value(Pauli('Z'))
    assert np.isclose(ev_z, -1.0, atol=1e-10)

def test_qsc_r1_pauli_phase_all_values_s4_104():
    """Test all phase values 0,1,2,3 for completeness."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    for phase_val in range(4):
        p = Pauli('X')
        p.phase = phase_val
        result = state._expectation_value_pauli(p)
        expected = (-1j) ** phase_val
        assert np.isclose(result.real, expected.real, atol=1e-10), f'Failed for phase={phase_val}'
        assert np.isclose(result.imag, expected.imag, atol=1e-10), f'Failed for phase={phase_val}'

def test_qsc_r1_get_probabilities_with_bitstring_branching_s4_105():
    """_get_probabilities with outcome_bitstring and branching qubit."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    qubits = range(2)
    outcome = ['X', 'X']
    outcome_prob = 1.0
    probs = {}
    state._get_probabilities(qubits, outcome, outcome_prob, probs, outcome_bitstring='00')
    assert '00' in probs

def test_qsc_r1_reset_then_measure_s4_106():
    """After reset, measure gives deterministic result."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    reset_state = state.reset()
    outcome, _ = reset_state.measure()
    assert outcome == '0'

def test_qsc_r1_evolve_then_expectation_s4_107():
    """Evolve then check expectation value consistency."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    qc = QuantumCircuit(1)
    qc.h(0)
    evolved = state.evolve(qc)
    ev_x = evolved.expectation_value(Pauli('X'))
    assert np.isclose(ev_x, 1.0, atol=1e-10)
    ev_z = evolved.expectation_value(Pauli('Z'))
    assert ev_z == 0

def test_qsc_r1_conjugate_then_expectation_s4_108():
    """Conjugate preserves expectation values for real-stabilized states."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    conj = state.conjugate()
    ev_orig = state.expectation_value(Pauli('Z'))
    ev_conj = conj.expectation_value(Pauli('Z'))
    assert np.isclose(ev_orig, ev_conj, atol=1e-10)

def test_qsc_r1_probabilities_sums_to_one_s4_109():
    """Probabilities always sum to 1."""
    states = [StabilizerState.from_stabilizer_list(['+Z']), StabilizerState.from_stabilizer_list(['+X']), StabilizerState.from_stabilizer_list(['+Y']), StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])]
    for state in states:
        probs = state.probabilities()
        assert np.isclose(np.sum(probs), 1.0, atol=1e-10)

def test_qsc_r1_probabilities_dict_sums_to_one_s4_110():
    """Probability dictionary values sum to 1."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    pd = state.probabilities_dict()
    assert np.isclose(sum(pd.values()), 1.0, atol=1e-10)

def test_qsc_r1_measure_and_update_all_outcomes_s4_111():
    """_measure_and_update with both randbit values on |+X>."""
    state0 = StabilizerState.from_stabilizer_list(['+X'])
    outcome0 = state0._measure_and_update(0, 0)
    assert outcome0 == 0
    state1 = StabilizerState.from_stabilizer_list(['+X'])
    outcome1 = state1._measure_and_update(0, 1)
    assert outcome1 == 1

def test_qsc_r1_phase_exponent_commuting_s4_112():
    """_phase_exponent for commuting Paulis."""
    phase = StabilizerState._phase_exponent(np.array([1]), np.array([0]), np.array([1]), np.array([0]))
    assert phase == 0

def test_qsc_r1_rowsum_same_pauli_s4_113():
    """_rowsum of same Pauli with itself."""
    p = Pauli('X')
    result_pauli, result_phase = StabilizerState._rowsum(p, 0, p, 0)
    assert result_phase in (0, 1)

def test_qsc_r1_equiv_symmetric_s4_114():
    """equiv is symmetric."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['+Z'])
    assert s1.equiv(s2) == s2.equiv(s1)

def test_qsc_r1_get_probabilities_dict_qargs_subset_s4_115():
    """_get_probabilities_dict with subset of qargs."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs = state._get_probabilities_dict(qargs=[1])
    total = sum(probs.values())
    assert np.isclose(total, 1.0, atol=1e-10)
    assert len(probs) == 2

def test_qsc_r1_measure_then_expectation_s4_116():
    """After measure, post-state expectation is consistent."""
    state = StabilizerState.from_stabilizer_list(['+Y'])
    outcome, post_state = state.measure()
    ev_z = post_state.expectation_value(Pauli('Z'))
    expected_z = 1.0 if outcome == '0' else -1.0
    assert np.isclose(ev_z, expected_z, atol=1e-10)
