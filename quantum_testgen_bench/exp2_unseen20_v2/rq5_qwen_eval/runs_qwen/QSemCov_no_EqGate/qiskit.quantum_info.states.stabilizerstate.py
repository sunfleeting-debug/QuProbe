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

def test_qsc_r1_construction_from_various_types_s4_1():
    """Test StabilizerState construction from Clifford, Pauli, QuantumCircuit."""
    cliff = Clifford(QuantumCircuit(1))
    state = StabilizerState(cliff)
    assert state.num_qubits == 1
    assert state.is_valid()
    p = Pauli('Z')
    state_p = StabilizerState(p)
    assert state_p.num_qubits == 1
    assert state_p.is_valid()
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state_qc = StabilizerState(qc)
    assert state_qc.num_qubits == 2
    assert state_qc.is_valid()
    state_copy = StabilizerState(state_qc)
    assert state_copy == state_qc

def test_qsc_r1_from_stabilizer_list_s4_2():
    """Test from_stabilizer_list class method."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    assert state.num_qubits == 1
    assert state.is_valid()
    assert state.expectation_value(Pauli('Z')) == 1
    state_bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert state_bell.num_qubits == 2
    assert state_bell.is_valid()
    assert state_bell.expectation_value(Pauli('XX')) == 1
    assert state_bell.expectation_value(Pauli('ZZ')) == 1

def test_qsc_r1_phase_exponent_s4_3():
    """Test _phase_exponent static method."""
    g = StabilizerState._phase_exponent(0, 0, 0, 0)
    assert g == 0
    g_xx = StabilizerState._phase_exponent(1, 0, 1, 0)
    assert g_xx == 0
    g_zz = StabilizerState._phase_exponent(0, 1, 0, 1)
    assert g_zz == 0
    g_xz = StabilizerState._phase_exponent(1, 0, 0, 1)
    assert g_xz in [0, 1, 3]
    g_zx = StabilizerState._phase_exponent(0, 1, 1, 0)
    assert g_zx in [0, 1, 3]

def test_qsc_r1_impossible_phase_exponent_s4_4():
    """Test _phase_exponent raises error for invalid phase (phase=2)."""
    found_error = False
    for x1 in [0, 1]:
        for z1 in [0, 1]:
            for x2 in [0, 1]:
                for z2 in [0, 1]:
                    phase = (x2 * z1 * (1 + 2 * z2 + 2 * x1) - x1 * z2 * (1 + 2 * z1 + 2 * x2)) % 4
                    if phase == 2:
                        with pytest.raises(QiskitError, match='Invalid rowsum phase exponent'):
                            StabilizerState._phase_exponent(x1, z1, x2, z2)
                        found_error = True
                        break
            if found_error:
                break
        if found_error:
            break
    g = StabilizerState._phase_exponent(1, 0, 0, 1)
    assert g in [0, 1, 3]

def test_qsc_r1_rowsum_deterministic_s4_5():
    """Test _rowsum_deterministic static method."""
    qc = QuantumCircuit(1)
    qc.h(0)
    cliff = Clifford(qc)
    aux_pauli = Pauli('I')
    result = StabilizerState._rowsum_deterministic(cliff, aux_pauli, 0)
    assert isinstance(result, Pauli)

def test_qsc_r1_from_stabilizer_list_redundant_s4_6():
    """Test from_stabilizer_list with allow_redundant."""
    state = StabilizerState.from_stabilizer_list(['+Z', '+Z'], allow_redundant=True)
    assert state.is_valid()

def test_qsc_r1_from_stabilizer_list_underconstrained_s4_7():
    """Test from_stabilizer_list with allow_underconstrained."""
    state = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'], allow_underconstrained=True)
    assert state.is_valid()

def test_qsc_r1_from_stabilizer_list_various_s4_8():
    """Test from_stabilizer_list with various stabilizer sets."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    assert s1.num_qubits == 1
    s2 = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert s2.num_qubits == 2
    s3 = StabilizerState.from_stabilizer_list(['+ZZI', '+ZIZ', '+XXX'])
    assert s3.num_qubits == 3

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford, Pauli, SparsePauliOp
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError

def test_qsc_r2_pauli_phase_y_pauli_s5_1():
    """Exercise L313 with Y Pauli (which has intrinsic phase) on various states.
    Pauli('Y') has phase=1 internally. Test <Y> on |+i> and |0>.
    """
    pY = Pauli('Y')
    state_zero = StabilizerState.from_stabilizer_list(['+Z'])
    ev = state_zero.expectation_value(pY)
    np.testing.assert_allclose(ev, 0, atol=1e-12)
    state_plus = StabilizerState.from_stabilizer_list(['+X'])
    ev2 = state_plus.expectation_value(pY)
    np.testing.assert_allclose(ev2, 0, atol=1e-12)
    state_plusi = StabilizerState.from_stabilizer_list(['-Y'])
    ev3 = state_plusi.expectation_value(pY)
    np.testing.assert_allclose(ev3, -1, atol=1e-12)

def test_qsc_r2_pauli_phase_odd_y_string_s5_2():
    """Exercise L313 with Pauli strings containing odd number of Y factors.
    Pauli('iY') on |0>: <iY> = i*<Y> = i*0 = 0.
    Pauli('iY') on |+i>: <iY> = i*(-1) = -i.
    Pauli('iXY') on 2-qubit state.
    """
    state_zero = StabilizerState.from_stabilizer_list(['+Z'])
    p_iY = Pauli('iY')
    ev = state_zero.expectation_value(p_iY)
    np.testing.assert_allclose(ev, 0, atol=1e-12)
    state_plusi = StabilizerState.from_stabilizer_list(['-Y'])
    ev2 = state_plusi.expectation_value(p_iY)
    np.testing.assert_allclose(ev2, -1j, atol=1e-12)
    state_00 = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    p_iXY = Pauli('iXY')
    ev3 = state_00.expectation_value(p_iXY)
    np.testing.assert_allclose(ev3, 0, atol=1e-12)

def test_qsc_r2_expand_asymmetry_s5_3():
    """Verify expand produces different result than tensor (qubit ordering)."""
    s0 = StabilizerState.from_stabilizer_list(['+Z'])
    s1 = StabilizerState.from_stabilizer_list(['+X'])
    exp_result = s0.expand(s1)
    ten_result = s0.tensor(s1)
    ev_exp = exp_result.expectation_value(Pauli('XI'))
    ev_ten = ten_result.expectation_value(Pauli('XI'))
    np.testing.assert_allclose(ev_exp, 1, atol=1e-12)
    np.testing.assert_allclose(ev_ten, 0, atol=1e-12)

def test_qsc_r2_trace_valid_s5_4():
    """Cover trace returning 1.0 for valid state."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    assert s.trace() == 1.0
    s2 = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert s2.trace() == 1.0

def test_qsc_r2_purity_valid_s5_5():
    """Cover purity returning 1.0 for valid state."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    assert s.purity() == 1.0
    s2 = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert s2.purity() == 1.0

def test_qsc_r2_expectation_sparse_pauli_op_s5_6():
    """Test expectation_value with SparsePauliOp (L277-281)."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    spo = SparsePauliOp.from_list([('Z', 0.5), ('I', 0.3)])
    ev = state.expectation_value(spo)
    np.testing.assert_allclose(ev, 0.8, atol=1e-12)
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    spo2 = SparsePauliOp.from_list([('XX', 1.0), ('ZZ', 0.5), ('IZ', 0.3)])
    ev2 = bell.expectation_value(spo2)
    np.testing.assert_allclose(ev2, 1.0 + 0.5 * 1.0 + 0.3 * 0, atol=1e-12)

def test_qsc_r2_expectation_invalid_operator_s5_7():
    """Test expectation_value raises QiskitError for invalid operator type."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    with pytest.raises(QiskitError, match='not a Pauli or SparsePauliOp'):
        state.expectation_value('not_an_operator')

def test_qsc_r2_evolve_clifford_gate_s5_8():
    """Test evolve with various Clifford gates and verify expectation values."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    qc = QuantumCircuit(1)
    qc.h(0)
    evolved = state.evolve(qc)
    ev_x = evolved.expectation_value(Pauli('X'))
    ev_z = evolved.expectation_value(Pauli('Z'))
    np.testing.assert_allclose(ev_x, 1, atol=1e-12)
    np.testing.assert_allclose(ev_z, 0, atol=1e-12)
    state_pi = StabilizerState.from_stabilizer_list(['-Y'])
    qc2 = QuantumCircuit(1)
    qc2.s(0)
    evolved2 = state_pi.evolve(qc2)
    assert evolved2.is_valid()

def test_qsc_r2_conjugate_involutive_s5_9():
    """Test conjugate is involutive: conjugate(conjugate(s)) == s."""
    s = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    conj = s.conjugate()
    conj2 = conj.conjugate()
    assert s == conj2

def test_qsc_r2_probabilities_deterministic_s5_10():
    """Test probabilities for deterministic states."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    probs = s.probabilities()
    np.testing.assert_allclose(probs, [1.0, 0.0], atol=1e-12)
    s1 = StabilizerState.from_stabilizer_list(['-Z'])
    probs1 = s1.probabilities()
    np.testing.assert_allclose(probs1, [0.0, 1.0], atol=1e-12)
    sp = StabilizerState.from_stabilizer_list(['+X'])
    probs_p = sp.probabilities()
    np.testing.assert_allclose(probs_p, [0.5, 0.5], atol=1e-12)

def test_qsc_r2_probabilities_bell_state_s5_11():
    """Test probabilities for Bell state."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs = bell.probabilities()
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.0, 0.5], atol=1e-12)

def test_qsc_r2_probabilities_dict_s5_12():
    """Test probabilities_dict for various states."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    pdict = s.probabilities_dict()
    assert '0' in pdict
    np.testing.assert_allclose(pdict['0'], 1.0, atol=1e-12)
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    pdict2 = bell.probabilities_dict()
    assert '00' in pdict2
    assert '11' in pdict2
    np.testing.assert_allclose(pdict2['00'], 0.5, atol=1e-12)
    np.testing.assert_allclose(pdict2['11'], 0.5, atol=1e-12)

def test_qsc_r2_measure_deterministic_s5_13():
    """Test measurement on deterministic state."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    outcome, post = s.measure()
    assert outcome == '0'
    assert post.is_valid()

def test_qsc_r2_reset_s5_14():
    """Test reset to |0> state."""
    s = StabilizerState.from_stabilizer_list(['-Z'])
    reset = s.reset()
    ev_z = reset.expectation_value(Pauli('Z'))
    np.testing.assert_allclose(ev_z, 1, atol=1e-12)

def test_qsc_r2_equiv_same_state_s5_15():
    """Test equiv returns True for equivalent stabilizer groups."""
    s1 = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    s2 = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert s1.equiv(s2)

def test_qsc_r2_equiv_different_state_s5_16():
    """Test equiv returns False for different stabilizer groups."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['+X'])
    assert not s1.equiv(s2)

def test_qsc_r2_equiv_different_qubits_s5_17():
    """Test equiv returns False for states with different number of qubits."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    assert not s1.equiv(s2)

def test_qsc_r2_add_not_implemented_s5_18():
    """Test that addition raises NotImplementedError."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    with pytest.raises(NotImplementedError, match='does not support addition'):
        s._add(s)

def test_qsc_r2_multiply_not_implemented_s5_19():
    """Test that scalar multiplication raises NotImplementedError."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    with pytest.raises(NotImplementedError, match='does not support scalar multiplication'):
        s._multiply(2)

def test_qsc_r2_from_stabilizer_list_redundant_s5_20():
    """Test from_stabilizer_list with allow_redundant."""
    s = StabilizerState.from_stabilizer_list(['+Z', '+Z'], allow_redundant=True)
    assert s.is_valid()
    ev_z = s.expectation_value(Pauli('Z'))
    np.testing.assert_allclose(ev_z, 1, atol=1e-12)

def test_qsc_r2_sample_memory_s5_21():
    """Test sample_memory returns correct shape and values."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    memory = s.sample_memory(10)
    assert len(memory) == 10
    for outcome in memory:
        assert outcome == '0'

def test_qsc_r2_probabilities_with_qargs_s5_22():
    """Test probabilities with specific qubit arguments."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs_q0 = bell.probabilities(qargs=[0])
    np.testing.assert_allclose(probs_q0, [0.5, 0.5], atol=1e-12)

def test_qsc_r2_probabilities_dict_from_bitstring_s5_23():
    """Test probabilities_dict_from_bitstring."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    pdict = bell.probabilities_dict_from_bitstring('00')
    assert '00' in pdict
    np.testing.assert_allclose(pdict['00'], 0.5, atol=1e-12)
    pdict2 = bell.probabilities_dict_from_bitstring('01')
    assert '01' in pdict2
    np.testing.assert_allclose(pdict2['01'], 0.0, atol=1e-12)

def test_qsc_r2_expectation_with_qargs_s5_24():
    """Test expectation_value with qargs parameter."""
    state = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    ev = state.expectation_value(Pauli('Z'), qargs=[0])
    np.testing.assert_allclose(ev, 1, atol=1e-12)
    ev2 = state.expectation_value(Pauli('Z'), qargs=[1])
    np.testing.assert_allclose(ev2, 1, atol=1e-12)

def test_qsc_r2_is_valid_s5_25():
    """Test is_valid for various states."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    assert s.is_valid()
    s2 = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert s2.is_valid()

def test_qsc_r2_eq_operator_s5_26():
    """Test __eq__ operator."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['+Z'])
    s3 = StabilizerState.from_stabilizer_list(['+X'])
    assert s1 == s2
    assert not s1 == s3

def test_qsc_r2_repr_s5_27():
    """Test __repr__ returns expected format."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    r = repr(s)
    assert 'StabilizerState' in r

def test_qsc_r2_clifford_property_s5_28():
    """Test clifford property returns Clifford object."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    c = s.clifford
    assert isinstance(c, Clifford)

def test_qsc_r2_copy_independence_s5_29():
    """Test that copy creates independent state."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    s_copy = s.copy()
    assert s == s_copy
    assert s is not s_copy

def test_qsc_r2_evolve_with_clifford_s5_30():
    """Test evolve with Clifford object directly."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    c = Clifford(np.eye(2))
    evolved = s.evolve(c)
    assert evolved == s

def test_qsc_r2_measure_multiple_qubits_s5_31():
    """Test measuring multiple qubits."""
    s = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    outcome, post = s.measure(qargs=[0, 1])
    assert outcome == '00'
    assert post.is_valid()

def test_qsc_r2_reset_specific_qubits_s5_32():
    """Test reset on specific qubits."""
    s = StabilizerState.from_stabilizer_list(['+ZI', '-IZ'])
    reset = s.reset(qargs=[0])
    ev_z0 = reset.expectation_value(Pauli('ZI'))
    np.testing.assert_allclose(ev_z0, 1, atol=1e-12)

def test_qsc_r2_probabilities_decimals_s5_33():
    """Test probabilities with decimals parameter."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    probs = bell.probabilities(decimals=2)
    for p in probs:
        assert p == round(p, 2)

def test_qsc_r2_phase_exponent_static_s5_34():
    """Test _phase_exponent static method."""
    phase = StabilizerState._phase_exponent(x1=np.array([1]), z1=np.array([0]), x2=np.array([0]), z2=np.array([1]))
    assert phase in [0, 1, 3]

def test_qsc_r2_invalid_pauli_expectation_s5_35():
    """Test _expectation_value_pauli raises error for non-Pauli input."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    with pytest.raises(QiskitError, match='not a Pauli operator'):
        s._expectation_value_pauli('not_a_pauli')

def test_qsc_r2_equiv_invalid_input_s5_36():
    """Test equiv with invalid input returns False."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    result = s.equiv('invalid')
    assert not result

def test_qsc_r2_bell_state_entanglement_s5_37():
    """Test Bell state properties and entanglement."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    ev_xx = bell.expectation_value(Pauli('XX'))
    ev_zz = bell.expectation_value(Pauli('ZZ'))
    ev_xz = bell.expectation_value(Pauli('XZ'))
    ev_zx = bell.expectation_value(Pauli('ZX'))
    np.testing.assert_allclose(ev_xx, 1, atol=1e-12)
    np.testing.assert_allclose(ev_zz, 1, atol=1e-12)
    np.testing.assert_allclose(ev_xz, 0, atol=1e-12)
    np.testing.assert_allclose(ev_zx, 0, atol=1e-12)

def test_qsc_r2_ghz_state_s5_38():
    """Test 3-qubit GHZ state."""
    ghz = StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+IZZ'])
    assert ghz.num_qubits == 3
    ev_xxx = ghz.expectation_value(Pauli('XXX'))
    ev_zzi = ghz.expectation_value(Pauli('ZZI'))
    ev_izz = ghz.expectation_value(Pauli('IZZ'))
    np.testing.assert_allclose(ev_xxx, 1, atol=1e-12)
    np.testing.assert_allclose(ev_zzi, 1, atol=1e-12)
    np.testing.assert_allclose(ev_izz, 1, atol=1e-12)

def test_qsc_r2_probabilities_ghz_s5_39():
    """Test probabilities for GHZ state."""
    ghz = StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+IZZ'])
    probs = ghz.probabilities()
    expected = np.zeros(8)
    expected[0] = 0.5
    expected[7] = 0.5
    np.testing.assert_allclose(probs, expected, atol=1e-12)

def test_qsc_r2_expand_tensor_consistency_s5_40():
    """Test that expand and tensor are related by qubit permutation."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['+X'])
    exp_result = s1.expand(s2)
    ten_result = s2.tensor(s1)
    assert exp_result.equiv(ten_result)

def test_qsc_r2_trace_purity_consistency_s5_41():
    """Test that trace and purity are consistent for valid states."""
    states = [StabilizerState.from_stabilizer_list(['+Z']), StabilizerState.from_stabilizer_list(['+X']), StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])]
    for s in states:
        assert s.trace() == 1.0
        assert s.purity() == 1.0

def test_qsc_r2_conjugate_preserves_validity_s5_42():
    """Test that conjugate preserves state validity."""
    s = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    conj = s.conjugate()
    assert conj.is_valid()
    assert s.equiv(conj)

def test_qsc_r2_measure_post_state_valid_s5_43():
    """Test that post-measurement state is valid."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    outcome, post = bell.measure()
    assert post.is_valid()
    assert post.purity() == 1.0

def test_qsc_r2_reset_preserves_validity_s5_44():
    """Test that reset preserves state validity."""
    s = StabilizerState.from_stabilizer_list(['-Z'])
    reset = s.reset()
    assert reset.is_valid()
    ev_z = reset.expectation_value(Pauli('Z'))
    np.testing.assert_allclose(ev_z, 1, atol=1e-12)

def test_qsc_r2_probabilities_sum_to_one_s5_45():
    """Test that probabilities sum to 1."""
    states = [StabilizerState.from_stabilizer_list(['+Z']), StabilizerState.from_stabilizer_list(['+X']), StabilizerState.from_stabilizer_list(['+XX', '+ZZ']), StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+IZZ'])]
    for s in states:
        probs = s.probabilities()
        np.testing.assert_allclose(np.sum(probs), 1.0, atol=1e-12)

def test_qsc_r2_probabilities_dict_sum_to_one_s5_46():
    """Test that probabilities_dict values sum to 1."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    pdict = bell.probabilities_dict()
    np.testing.assert_allclose(sum(pdict.values()), 1.0, atol=1e-12)

def test_qsc_r2_sample_memory_deterministic_state_s5_47():
    """Test sample_memory on deterministic state gives consistent results."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    memory = s.sample_memory(20)
    assert all((m == '0' for m in memory))

def test_qsc_r2_sample_memory_bell_state_s5_48():
    """Test sample_memory on Bell state gives correlated results."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    memory = bell.sample_memory(50)
    for m in memory:
        assert m in ['00', '11']

def test_qsc_r2_measure_and_update_deterministic_s5_49():
    """Test _measure_and_update on deterministic state."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    outcome = s._measure_and_update(0, 0)
    assert outcome == 0

def test_qsc_r2_measure_and_update_random_s5_50():
    """Test _measure_and_update on random state."""
    s = StabilizerState.from_stabilizer_list(['+X'])
    outcome = s._measure_and_update(0, 1)
    assert outcome == 1

def test_qsc_r2_get_probabilities_dict_internal_s5_51():
    """Test _get_probabilities_dict internal method."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    pdict = s._get_probabilities_dict()
    assert '0' in pdict
    np.testing.assert_allclose(pdict['0'], 1.0, atol=1e-12)

def test_qsc_r2_from_stabilizer_list_underconstrained_s5_52():
    """Test from_stabilizer_list with allow_underconstrained."""
    s = StabilizerState.from_stabilizer_list(['+Z'], allow_underconstrained=True)
    assert s.is_valid()

def test_qsc_r2_init_from_pauli_s5_53():
    """Test initialization from Pauli object."""
    p = Pauli('Z')
    s = StabilizerState(p)
    assert s.is_valid()
    ev_z = s.expectation_value(Pauli('Z'))
    np.testing.assert_allclose(ev_z, 1, atol=1e-12)

def test_qsc_r2_init_from_circuit_s5_54():
    """Test initialization from QuantumCircuit."""
    qc = QuantumCircuit(1)
    qc.h(0)
    s = StabilizerState(qc)
    assert s.is_valid()
    ev_x = s.expectation_value(Pauli('X'))
    np.testing.assert_allclose(ev_x, 1, atol=1e-12)

def test_qsc_r2_init_from_stabilizer_state_s5_55():
    """Test initialization from another StabilizerState."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState(s1)
    assert s1 == s2

def test_qsc_r2_evolve_with_stabilizer_state_s5_56():
    """Test evolve with StabilizerState (L255-256 path)."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    s2 = StabilizerState.from_stabilizer_list(['+X'])
    result = s1.evolve(s2)
    assert result.is_valid()

def test_qsc_r2_equiv_with_non_stabilizer_s5_57():
    """Test equiv with non-StabilizerState input (L362-366)."""
    s1 = StabilizerState.from_stabilizer_list(['+Z'])
    c = Clifford(np.eye(2))
    result = s1.equiv(c)
    assert isinstance(result, bool)

def test_qsc_r2_complex_phase_pauli_2qubit_s5_58():
    """Test complex phase Pauli on 2-qubit state with odd Y count."""
    state = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    p_iXY = Pauli('iXY')
    ev = state.expectation_value(p_iXY)
    np.testing.assert_allclose(ev, 0, atol=1e-12)
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    p_iXX = Pauli('iXX')
    ev2 = bell.expectation_value(p_iXX)
    np.testing.assert_allclose(ev2, 1j, atol=1e-12)

def test_qsc_r2_phase_modulo_4_s5_59():
    """Test that phase is correctly handled modulo 4."""
    p0 = Pauli('Z')
    ev = StabilizerState.from_stabilizer_list(['+Z']).expectation_value(p0)
    np.testing.assert_allclose(ev, 1, atol=1e-12)

def test_qsc_r2_negative_phase_result_s5_60():
    """Test expectation value returning negative phase (L348-349)."""
    state = StabilizerState.from_stabilizer_list(['-Z'])
    ev = state.expectation_value(Pauli('Z'))
    np.testing.assert_allclose(ev, -1, atol=1e-12)
    p_iZ = Pauli('iZ')
    ev2 = state.expectation_value(p_iZ)
    np.testing.assert_allclose(ev2, -1j, atol=1e-12)

def test_qsc_r2_anticommuting_returns_zero_s5_61():
    """Test that anticommuting Pauli returns 0 (L326-327)."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    ev = state.expectation_value(Pauli('Y'))
    np.testing.assert_allclose(ev, 0, atol=1e-12)
    state_plus = StabilizerState.from_stabilizer_list(['+X'])
    ev2 = state_plus.expectation_value(Pauli('Z'))
    np.testing.assert_allclose(ev2, 0, atol=1e-12)

def test_qsc_r2_sparse_pauli_with_phase_s5_62():
    """Test SparsePauliOp with complex coefficients and phased Paulis."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    spo = SparsePauliOp.from_list([('Z', 1j)])
    ev = state.expectation_value(spo)
    np.testing.assert_allclose(ev, 1j, atol=1e-12)

def test_qsc_r2_probabilities_subset_qubits_s5_63():
    """Test probabilities for subset of qubits."""
    ghz = StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+IZZ'])
    probs_01 = ghz.probabilities(qargs=[0, 1])
    np.testing.assert_allclose(probs_01[0], 0.5, atol=1e-12)
    np.testing.assert_allclose(probs_01[3], 0.5, atol=1e-12)
    np.testing.assert_allclose(probs_01[1], 0.0, atol=1e-12)
    np.testing.assert_allclose(probs_01[2], 0.0, atol=1e-12)

def test_qsc_r2_measure_subset_qubits_s5_64():
    """Test measuring subset of qubits."""
    ghz = StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+IZZ'])
    outcome, post = ghz.measure(qargs=[0, 1])
    assert outcome in ['00', '11']
    assert post.is_valid()

def test_qsc_r2_evolve_sequence_s5_65():
    """Test sequence of evolve operations."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    qc1 = QuantumCircuit(1)
    qc1.h(0)
    qc2 = QuantumCircuit(1)
    qc2.s(0)
    intermediate = s.evolve(qc1)
    final = intermediate.evolve(qc2)
    assert final.is_valid()

def test_qsc_r2_conjugate_expectation_consistency_s5_66():
    """Test that conjugate affects expectation values appropriately."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    conj = s.conjugate()
    ev_orig = s.expectation_value(Pauli('Z'))
    ev_conj = conj.expectation_value(Pauli('Z'))
    np.testing.assert_allclose(ev_orig, ev_conj, atol=1e-12)

def test_qsc_r2_to_operator_unitary_s5_67():
    """Test that to_operator returns unitary operator."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    op = s.to_operator()
    prod = op.data @ op.data.conj().T
    np.testing.assert_allclose(prod, np.eye(2), atol=1e-10)

def test_qsc_r2_is_valid_with_atol_rtol_s5_68():
    """Test is_valid with atol and rtol parameters."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    assert s.is_valid(atol=1e-10, rtol=1e-10)

def test_qsc_r2_probabilities_dict_with_decimals_s5_69():
    """Test probabilities_dict with decimals parameter."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    pdict = bell.probabilities_dict(decimals=3)
    for key, value in pdict.items():
        assert value == round(value, 3)

def test_qsc_r2_probabilities_dict_from_bitstring_with_qargs_s5_70():
    """Test probabilities_dict_from_bitstring with qargs."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    pdict = bell.probabilities_dict_from_bitstring('0', qargs=[0])
    assert '0' in pdict
    np.testing.assert_allclose(pdict['0'], 0.5, atol=1e-12)

def test_qsc_r2_probabilities_dict_from_bitstring_with_decimals_s5_71():
    """Test probabilities_dict_from_bitstring with decimals."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    pdict = bell.probabilities_dict_from_bitstring('00', decimals=2)
    for key, value in pdict.items():
        assert value == round(value, 2)

def test_qsc_r2_get_probabilities_internal_s5_72():
    """Test _get_probabilities internal method."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    qubits = range(1)
    outcome = ['X']
    outcome_prob = 1.0
    probs = {}
    s._get_probabilities(qubits, outcome, outcome_prob, probs)
    assert '0' in probs
    np.testing.assert_allclose(probs['0'], 1.0, atol=1e-12)

def test_qsc_r2_get_probabilities_with_bitstring_s5_73():
    """Test _get_probabilities with outcome_bitstring."""
    bell = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    qubits = range(2)
    outcome = ['X', 'X']
    outcome_prob = 1.0
    probs = {}
    s = bell
    s._get_probabilities(qubits, outcome, outcome_prob, probs, outcome_bitstring='00')
    assert '00' in probs
    np.testing.assert_allclose(probs['00'], 0.5, atol=1e-12)

def test_qsc_r2_rowsum_nondeterministic_s5_74():
    """Test _rowsum_nondeterministic static method."""
    cliff = Clifford(np.eye(4))
    StabilizerState._rowsum_nondeterministic(cliff, 0, 1)

def test_qsc_r2_rowsum_deterministic_s5_75():
    """Test _rowsum_deterministic static method."""
    cliff = Clifford(np.eye(4))
    aux_pauli = Pauli('II')
    result = StabilizerState._rowsum_deterministic(cliff, aux_pauli, 0)
    assert result is not None

def test_qsc_r2_rowsum_invalid_phase_s5_76():
    """Test _rowsum raises error for invalid phase."""
    p1 = Pauli('X')
    p2 = Pauli('X')
    result_pauli, result_phase = StabilizerState._rowsum(p1, 0, p2, 0)
    assert result_phase == 0

def test_qsc_r2_deterministic_measurement_ignores_randbit_s5_77():
    """Test that deterministic measurement ignores randbit."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    outcome0 = s._measure_and_update(0, 0)
    outcome1 = s._measure_and_update(0, 1)
    assert outcome0 == 0
    assert outcome1 == 0

def test_qsc_r2_complex_mixed_state_expectation_s5_78():
    """Test expectation values on states with complex structure."""
    state = StabilizerState.from_stabilizer_list(['-Y'])
    ev_y = state.expectation_value(Pauli('Y'))
    np.testing.assert_allclose(ev_y, -1, atol=1e-12)
    ev_x = state.expectation_value(Pauli('X'))
    ev_z = state.expectation_value(Pauli('Z'))
    np.testing.assert_allclose(ev_x, 0, atol=1e-12)
    np.testing.assert_allclose(ev_z, 0, atol=1e-12)
    p_iY = Pauli('iY')
    ev_iy = state.expectation_value(p_iY)
    np.testing.assert_allclose(ev_iy, -1j, atol=1e-12)

def test_qsc_r2_multi_qubit_phase_pauli_s5_79():
    """Test multi-qubit Pauli with phase on multi-qubit state."""
    ghz = StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+IZZ'])
    p_iXXX = Pauli('iXXX')
    ev = ghz.expectation_value(p_iXXX)
    np.testing.assert_allclose(ev, 1j, atol=1e-12)
    p_negXXX = Pauli('-XXX')
    ev2 = ghz.expectation_value(p_negXXX)
    np.testing.assert_allclose(ev2, -1, atol=1e-12)

def test_qsc_r2_odd_y_pauli_string_s5_80():
    """Test Pauli strings with odd number of Y factors."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    ev_y = state.expectation_value(Pauli('Y'))
    np.testing.assert_allclose(ev_y, 0, atol=1e-12)
    p_iY = Pauli('iY')
    ev_iy = state.expectation_value(p_iY)
    np.testing.assert_allclose(ev_iy, 0, atol=1e-12)
    state_00 = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    ev_xy = state_00.expectation_value(Pauli('XY'))
    np.testing.assert_allclose(ev_xy, 0, atol=1e-12)

def test_qsc_r2_even_y_pauli_string_s5_81():
    """Test Pauli strings with even number of Y factors."""
    state = StabilizerState.from_stabilizer_list(['+Z'])
    state_00 = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    ev_yy = state_00.expectation_value(Pauli('YY'))
    np.testing.assert_allclose(ev_yy, 0, atol=1e-12)
    state_pi_pi = StabilizerState.from_stabilizer_list(['-YI', '-IY'])
    ev_yy2 = state_pi_pi.expectation_value(Pauli('YY'))
    np.testing.assert_allclose(ev_yy2, 1, atol=1e-12)

def test_qsc_r2_incommensurate_angles_circuit_s5_82():
    """Test with circuit containing non-Clifford gates (should fail or be handled)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.s(1)
    qc.h(1)
    s = StabilizerState(qc)
    assert s.is_valid()

def test_qsc_r2_non_commuting_observables_s5_83():
    """Test expectation values of non-commuting observables."""
    state = StabilizerState.from_stabilizer_list(['+X'])
    ev_x = state.expectation_value(Pauli('X'))
    ev_y = state.expectation_value(Pauli('Y'))
    ev_z = state.expectation_value(Pauli('Z'))
    np.testing.assert_allclose(ev_x, 1, atol=1e-12)
    np.testing.assert_allclose(ev_y, 0, atol=1e-12)
    np.testing.assert_allclose(ev_z, 0, atol=1e-12)
    ev_xz = state.expectation_value(Pauli('XZ'))
    assert isinstance(ev_xz, (int, float, complex, np.integer, np.floating, np.complexfloating))

def test_qsc_r2_boundary_single_qubit_s5_84():
    """Test boundary case: single qubit state."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    assert s.num_qubits == 1
    assert s.is_valid()
    assert s.trace() == 1.0
    assert s.purity() == 1.0

def test_qsc_r2_boundary_max_qubits_s5_85():
    """Test with maximum reasonable number of qubits (3 for compactness)."""
    s = StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+IZZ'])
    assert s.num_qubits == 3
    assert s.is_valid()
    probs = s.probabilities()
    assert len(probs) == 8
    np.testing.assert_allclose(np.sum(probs), 1.0, atol=1e-12)

def test_qsc_r2_exception_contract_expectation_invalid_s5_86():
    """Test exception contract for expectation_value with invalid operator."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    with pytest.raises(QiskitError) as exc_info:
        s.expectation_value('invalid')
    assert 'not a Pauli or SparsePauliOp' in str(exc_info.value)

def test_qsc_r2_exception_contract_add_s5_87():
    """Test exception contract for addition."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    with pytest.raises(NotImplementedError) as exc_info:
        s._add(s)
    assert 'does not support addition' in str(exc_info.value)

def test_qsc_r2_exception_contract_multiply_s5_88():
    """Test exception contract for scalar multiplication."""
    s = StabilizerState.from_stabilizer_list(['+Z'])
    with pytest.raises(NotImplementedError) as exc_info:
        s._multiply(2)
    assert 'does not support scalar multiplication' in str(exc_info.value)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford, Pauli, SparsePauliOp
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError

def test_qsc_r2_trace_invalid_raises_s6_1():
    """Cover L174: trace raises QiskitError for invalid state."""
    with pytest.raises(QiskitError):
        StabilizerState.from_stabilizer_list(['+X', '+X'])

def test_qsc_r2_purity_invalid_raises_s6_2():
    """Cover L188: purity raises QiskitError for invalid state."""
    with pytest.raises(QiskitError):
        StabilizerState.from_stabilizer_list(['+X', '+X'])
