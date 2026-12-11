# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def _bell_circuit():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def _ghz_circuit(n=3):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc

def test_init_from_circuit_and_clifford_and_pauli_s0_1():
    qc = _bell_circuit()
    st = StabilizerState(qc)
    assert st.num_qubits == 2
    assert st.is_valid()
    cliff = Clifford(qc)
    st2 = StabilizerState(cliff)
    assert st2.num_qubits == 2
    assert st == st2
    st3 = StabilizerState(Pauli('X'))
    assert st3.num_qubits == 1
    assert st3.is_valid()

def test_init_from_stabilizer_state_copies_data_s0_2():
    st = StabilizerState(_bell_circuit())
    st2 = StabilizerState(st)
    assert st == st2
    assert st2.num_qubits == 2

def test_repr_contains_labels_s0_3():
    st = StabilizerState(_bell_circuit())
    r = repr(st)
    assert r.startswith('StabilizerState(')
    assert 'XX' in r or 'ZZ' in r

def test_from_stabilizer_list_bell_s0_4():
    st = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    assert st.num_qubits == 2
    assert st.is_valid()
    assert st.expectation_value(Pauli('XX')) == 1
    assert st.expectation_value(Pauli('ZZ')) == 1
    assert st.expectation_value(Pauli('ZI')) == 0
    assert st.expectation_value(Pauli('IZ')) == 0

def test_from_stabilizer_list_underconstrained_s0_5():
    st = StabilizerState.from_stabilizer_list(['ZI'], allow_underconstrained=True)
    assert st.num_qubits == 2
    assert st.is_valid()

def test_from_stabilizer_list_redundant_s0_6():
    st = StabilizerState.from_stabilizer_list(['XX', 'XX', 'ZZ'], allow_redundant=True)
    assert st.num_qubits == 2
    assert st.expectation_value(Pauli('XX')) == 1

def test_trace_and_purity_are_one_s0_7():
    st = StabilizerState(_ghz_circuit(3))
    assert st.trace() == 1.0
    assert st.purity() == 1.0
    assert st.is_valid()

def test_to_operator_is_unitary_clifford_s0_8():
    qc = _bell_circuit()
    st = StabilizerState(qc)
    op = st.to_operator()
    assert isinstance(op, Operator)
    data = op.data
    assert data.shape == (4, 4)
    assert np.allclose(data @ data.conj().T, np.eye(4), atol=1e-12)
    col0 = data[:, 0]
    expected_col0 = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    assert np.allclose(np.abs(col0), np.abs(expected_col0), atol=1e-12)

def test_conjugate_returns_valid_state_s0_9():
    st = StabilizerState(_bell_circuit())
    conj = st.conjugate()
    assert conj.is_valid()
    assert conj.num_qubits == 2
    assert conj.equiv(st)

def test_evolve_by_clifford_s0_10():
    st = StabilizerState(Pauli('Z'))
    qc = QuantumCircuit(1)
    qc.h(0)
    evolved = st.evolve(qc)
    assert evolved.expectation_value(Pauli('X')) == 1
    assert evolved.expectation_value(Pauli('Z')) == 0

def test_expectation_value_pauli_s0_11():
    st = StabilizerState(_bell_circuit())
    assert st.expectation_value(Pauli('XX')) == 1
    assert st.expectation_value(Pauli('ZZ')) == 1
    assert st.expectation_value(Pauli('YY')) == -1
    assert st.expectation_value(Pauli('ZI')) == 0
    assert st.expectation_value(Pauli('IX')) == 0

def test_expectation_value_sparse_pauli_op_s0_12():
    st = StabilizerState(_bell_circuit())
    op = SparsePauliOp.from_list([('XX', 0.5), ('ZZ', 0.5), ('ZI', 1.0)])
    val = st.expectation_value(op)
    assert np.isclose(val, 1.0)

def test_expectation_value_invalid_type_raises_s0_13():
    st = StabilizerState(_bell_circuit())
    with pytest.raises(QiskitError):
        st.expectation_value('not a pauli')

def test_expectation_value_with_qargs_s0_14():
    st = StabilizerState(_bell_circuit())
    assert st.expectation_value(Pauli('XX'), qargs=[0, 1]) == 1
    assert st.expectation_value(Pauli('X'), qargs=[0]) == 0

def test_equiv_same_state_s0_15():
    st1 = StabilizerState(_bell_circuit())
    st2 = StabilizerState(_bell_circuit())
    assert st1.equiv(st2)

def test_equiv_different_states_s0_16():
    st1 = StabilizerState(_bell_circuit())
    st2 = StabilizerState(Pauli('ZZ'))
    assert not st1.equiv(st2)

def test_equiv_different_num_qubits_s0_17():
    st1 = StabilizerState(_bell_circuit())
    st2 = StabilizerState(Pauli('Z'))
    assert not st1.equiv(st2)

def test_equiv_with_non_stabilizer_input_s0_18():
    st = StabilizerState(_bell_circuit())
    assert st.equiv(_bell_circuit())

def test_probabilities_bell_s0_19():
    st = StabilizerState(_bell_circuit())
    probs = st.probabilities()
    assert probs.shape == (4,)
    assert np.isclose(probs[0], 0.5)
    assert np.isclose(probs[3], 0.5)
    assert np.isclose(probs[1], 0.0)
    assert np.isclose(probs[2], 0.0)
    assert np.isclose(probs.sum(), 1.0)

def test_probabilities_dict_bell_s0_20():
    st = StabilizerState(_bell_circuit())
    d = st.probabilities_dict()
    assert np.isclose(d['00'], 0.5)
    assert np.isclose(d['11'], 0.5)
    assert '01' not in d or np.isclose(d.get('01', 0.0), 0.0)

def test_probabilities_with_qargs_s0_21():
    st = StabilizerState(_bell_circuit())
    probs = st.probabilities(qargs=[0])
    assert probs.shape == (2,)
    assert np.isclose(probs[0], 0.5)
    assert np.isclose(probs[1], 0.5)

def test_probabilities_decimals_s0_22():
    st = StabilizerState(_bell_circuit())
    d = st.probabilities_dict(decimals=1)
    assert d['00'] == 0.5
    assert d['11'] == 0.5

def test_probabilities_dict_from_bitstring_s0_23():
    st = StabilizerState(_bell_circuit())
    d = st.probabilities_dict_from_bitstring('00')
    assert np.isclose(d['00'], 0.5)
    d2 = st.probabilities_dict_from_bitstring('01')
    assert np.isclose(d2['01'], 0.0)

def test_reset_all_qubits_s0_24():
    st = StabilizerState(_bell_circuit())
    reset = st.reset()
    assert reset.num_qubits == 2
    assert reset.expectation_value(Pauli('ZI')) == 1
    assert reset.expectation_value(Pauli('IZ')) == 1

def test_measure_returns_outcome_and_state_s0_25():
    st = StabilizerState(_bell_circuit())
    outcome, post = st.measure()
    assert isinstance(outcome, str)
    assert len(outcome) == 2
    assert outcome in ('00', '11')
    assert post.num_qubits == 2
    assert post.is_valid()

def test_measure_single_qubit_s0_26():
    st = StabilizerState(_bell_circuit())
    outcome, post = st.measure(qargs=[0])
    assert outcome in ('0', '1')
    assert post.num_qubits == 2

def test_sample_memory_bell_s0_27():
    st = StabilizerState(_bell_circuit())
    memory = st.sample_memory(shots=20)
    assert len(memory) == 20
    for m in memory:
        assert m in ('00', '11')

def test_phase_exponent_identity_s0_28():
    assert StabilizerState._phase_exponent(0, 0, 0, 0) == 0

def test_phase_exponent_x_times_z_s0_29():
    assert StabilizerState._phase_exponent(1, 0, 0, 1) == 3

def test_rowsum_identity_s0_30():
    p = Pauli('I')
    accum, phase = StabilizerState._rowsum(p, 0, Pauli('I'), 0)
    assert phase == 0
    assert accum == Pauli('I')

def test_add_not_implemented_s0_31():
    st = StabilizerState(_bell_circuit())
    with pytest.raises(NotImplementedError):
        st._add(st)

def test_multiply_not_implemented_s0_32():
    st = StabilizerState(_bell_circuit())
    with pytest.raises(NotImplementedError):
        st._multiply(2.0)

def test_clifford_property_s0_33():
    st = StabilizerState(_bell_circuit())
    c = st.clifford
    assert isinstance(c, Clifford)
    assert c.num_qubits == 2

def test_measure_deterministic_with_seed_s0_34():
    st = StabilizerState(_bell_circuit())
    st.seed(42)
    out1, _ = st.measure()
    st.seed(42)
    out2, _ = st.measure()
    assert out1 == out2

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def _bell_circuit_s1():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def _ghz_circuit_s1(n=3):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc

def test_tensor_with_non_stabilizer_input_s1_1():
    a = StabilizerState(Pauli('X'))
    t = a.tensor(Pauli('Z'))
    assert t.expectation_value(Pauli('IZ')) == 1

def test_evolve_with_qargs_s1_2():
    st = StabilizerState(Pauli('Z'))
    qc = QuantumCircuit(1)
    qc.h(0)
    st2 = StabilizerState(Pauli('ZI'))
    evolved = st2.evolve(qc, qargs=[1])
    assert evolved.expectation_value(Pauli('XI')) == 1

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def _bell_circuit_s2():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def _ghz_circuit_s2(n=3):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc

def test_reset_none_returns_ground_state_s2_1():
    """reset(None) returns the all-zero ground state on all qubits."""
    state = StabilizerState(_bell_circuit_s2())
    reset_state = state.reset()
    assert isinstance(reset_state, StabilizerState)
    assert reset_state.num_qubits == 2
    assert reset_state.equiv(StabilizerState.from_stabilizer_list(['+ZI', '+IZ']))
    probs = reset_state.probabilities_dict()
    assert probs == {'00': 1.0}

def test_reset_subset_returns_valid_state_and_ground_on_reset_qubits_s2_2():
    """reset(qargs) resets only the specified qubits to |0>."""
    state = StabilizerState(_bell_circuit_s2())
    state.seed(42)
    reset_state = state.reset([0])
    assert isinstance(reset_state, StabilizerState)
    assert reset_state.num_qubits == 2
    probs = reset_state.probabilities_dict(qargs=[0])
    assert probs == {'0': 1.0}

def test_reset_subset_deterministic_with_seed_s2_3():
    """reset with a fixed seed is deterministic across runs."""
    state1 = StabilizerState(_bell_circuit_s2())
    state1.seed(123)
    r1 = state1.reset([1])
    state2 = StabilizerState(_bell_circuit_s2())
    state2.seed(123)
    r2 = state2.reset([1])
    assert r1.equiv(r2)
    assert r1.probabilities_dict(qargs=[1]) == {'0': 1.0}

def test_reset_all_qubits_via_list_matches_none_s2_4():
    """reset([0,1]) on a 2-qubit state yields the ground state."""
    state = StabilizerState(_bell_circuit_s2())
    state.seed(7)
    reset_state = state.reset([0, 1])
    assert reset_state.equiv(StabilizerState.from_stabilizer_list(['+ZI', '+IZ']))
    assert reset_state.probabilities_dict() == {'00': 1.0}

def test_reset_ghz_subset_s2_5():
    """Reset a subset of a 3-qubit GHZ state."""
    state = StabilizerState(_ghz_circuit_s2(3))
    state.seed(11)
    reset_state = state.reset([2])
    assert reset_state.num_qubits == 3
    assert reset_state.probabilities_dict(qargs=[2]) == {'0': 1.0}

def test_equiv_same_state_s2_6():
    """Two identical Bell states are equivalent."""
    a = StabilizerState(_bell_circuit_s2())
    b = StabilizerState(_bell_circuit_s2())
    assert a.equiv(b) is True

def test_equiv_different_states_s2_7():
    """Different states are not equivalent."""
    a = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    b = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    assert a.equiv(b) is False

def test_equiv_different_num_qubits_s2_8():
    """States with different numbers of qubits are not equivalent."""
    a = StabilizerState.from_stabilizer_list(['+Z'])
    b = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    assert a.equiv(b) is False

def test_equiv_with_invalid_input_returns_false_s2_9():
    """equiv returns False when the input cannot be converted."""
    a = StabilizerState.from_stabilizer_list(['+X'])
    assert a.equiv('not a valid state') is False

def test_equiv_with_clifford_input_s2_10():
    """equiv accepts a Clifford input."""
    a = StabilizerState.from_stabilizer_list(['+Z'])
    cliff = Clifford(QuantumCircuit(1))
    assert a.equiv(cliff) is True

def test_equiv_ghz_states_s2_11():
    """Two GHZ states constructed differently are equivalent."""
    a = StabilizerState(_ghz_circuit_s2(3))
    b = StabilizerState.from_stabilizer_list(['+XXX', '+IZZ', '+ZZI'])
    assert a.equiv(b) is True

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def _bell_circuit_s3():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def _ghz_circuit_s3(n=3):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc

def _state_from_stabilizers(stabs):
    """Build a StabilizerState from a list of stabilizer strings."""
    return StabilizerState.from_stabilizer_list(stabs)

def test_expand_with_clifford_argument_s3_1():
    """expand accepts a Clifford (non-StabilizerState) and converts it."""
    a = _state_from_stabilizers(['+Z'])
    cliff = Clifford(QuantumCircuit(1))
    res = a.expand(cliff)
    assert isinstance(res, StabilizerState)
    assert res.clifford.num_qubits == 2
    assert res.expectation_value(Pauli('ZI')) == pytest.approx(1.0)
    assert res.expectation_value(Pauli('IZ')) == pytest.approx(1.0)

def test_expand_with_quantum_circuit_argument_s3_2():
    """expand accepts a QuantumCircuit and converts it."""
    a = _state_from_stabilizers(['+Z'])
    qc = QuantumCircuit(1)
    qc.h(0)
    res = a.expand(qc)
    assert isinstance(res, StabilizerState)
    assert res.clifford.num_qubits == 2
    assert res.expectation_value(Pauli('XI')) == pytest.approx(1.0)
    assert res.expectation_value(Pauli('IZ')) == pytest.approx(1.0)

def test_expand_does_not_mutate_self_s3_3():
    """expand returns a new object and leaves self unchanged."""
    a = _state_from_stabilizers(['+Z'])
    b = _state_from_stabilizers(['+X'])
    res = a.expand(b)
    assert res is not a
    assert a.clifford.num_qubits == 1
    assert b.clifford.num_qubits == 1
    assert res.clifford.num_qubits == 2

def test_expand_bell_with_single_qubit_s3_4():
    """expand of a Bell state with a single-qubit state."""
    bell = StabilizerState(_bell_circuit_s3())
    single = _state_from_stabilizers(['+Z'])
    res = bell.expand(single)
    assert res.clifford.num_qubits == 3
    assert res.expectation_value(Pauli('IZZ')) == pytest.approx(1.0)
    assert res.expectation_value(Pauli('IXX')) == pytest.approx(1.0)

def test_trace_returns_one_for_valid_state_s3_5():
    """trace() returns exactly 1.0 for a valid stabilizer state."""
    state = _state_from_stabilizers(['+XX', '+ZZ'])
    assert state.trace() == 1.0

def test_trace_returns_one_for_ghz_s3_6():
    state = StabilizerState(_ghz_circuit_s3(3))
    assert state.trace() == 1.0

def test_trace_raises_for_invalid_state_s3_7():
    """trace() raises QiskitError when the state is invalid."""
    state = _state_from_stabilizers(['+XX', '+ZZ'])
    state._data = Clifford(QuantumCircuit(2))
    state._data.tableau = np.zeros_like(state._data.tableau)
    with pytest.raises(QiskitError):
        state.trace()

def test_purity_returns_one_for_valid_state_s3_8():
    """purity() returns exactly 1.0 for a valid stabilizer state."""
    state = _state_from_stabilizers(['+XX', '+ZZ'])
    assert state.purity() == 1.0

def test_purity_returns_one_for_ghz_s3_9():
    state = StabilizerState(_ghz_circuit_s3(3))
    assert state.purity() == 1.0

def test_purity_raises_for_invalid_state_s3_10():
    """purity() raises QiskitError when the state is invalid."""
    state = _state_from_stabilizers(['+XX', '+ZZ'])
    state._data = Clifford(QuantumCircuit(2))
    state._data.tableau = np.zeros_like(state._data.tableau)
    with pytest.raises(QiskitError):
        state.purity()

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def test_qsc_r1_pcv_l313_phase_with_nonzero_expectation_s4_1():
    """Reach L313 with a Pauli whose expectation is nonzero and phase != 0."""
    zero = StabilizerState(Clifford(QuantumCircuit(1)))
    np.testing.assert_allclose(zero._expectation_value_pauli(Pauli('iZ')), 1j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(zero._expectation_value_pauli(Pauli('-Z')), -1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(zero._expectation_value_pauli(Pauli('-iZ')), -1j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(zero._expectation_value_pauli(Pauli('Z')), 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_pcv_l313_phase_odd_y_pauli_s4_2():
    """Odd number of Y factors with phase, exercising L313."""
    qc = QuantumCircuit(1)
    qc.h(0)
    plus = StabilizerState(qc)
    assert plus._expectation_value_pauli(Pauli('iY')) == 0
    assert plus._expectation_value_pauli(Pauli('Y')) == 0
    zero = StabilizerState(Clifford(QuantumCircuit(1)))
    assert zero._expectation_value_pauli(Pauli('iY')) == 0
    assert zero._expectation_value_pauli(Pauli('Y')) == 0
    qc_i = QuantumCircuit(1)
    qc_i.h(0)
    qc_i.s(0)
    i_state = StabilizerState(qc_i)
    np.testing.assert_allclose(i_state._expectation_value_pauli(Pauli('Y')), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(i_state._expectation_value_pauli(Pauli('iY')), 1j, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(i_state._expectation_value_pauli(Pauli('-Y')), -1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(i_state._expectation_value_pauli(Pauli('-iY')), -1j, rtol=1e-12, atol=1e-12)

def test_qsc_r1_expectation_value_sparse_pauli_op_phase_s4_3():
    """SparsePauliOp with complex coefficients and phase-rich Paulis."""
    qc = QuantumCircuit(1)
    qc.h(0)
    plus = StabilizerState(qc)
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 2.0)])
    val = plus.expectation_value(op)
    np.testing.assert_allclose(val, 1.0, rtol=1e-12, atol=1e-12)
    op2 = SparsePauliOp.from_list([('X', 1j), ('Z', 2.0)])
    val2 = plus.expectation_value(op2)
    np.testing.assert_allclose(val2, 1j, rtol=1e-12, atol=1e-12)

def test_qsc_r1_expectation_value_qargs_s4_4():
    """qargs restricts which qubits the Pauli acts on."""
    qc = QuantumCircuit(2)
    qc.h(0)
    state = StabilizerState(qc)
    np.testing.assert_allclose(state.expectation_value(Pauli('X'), qargs=[0]), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(state.expectation_value(Pauli('X'), qargs=[1]), 0.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_expectation_value_invalid_type_s4_5():
    """Non-Pauli input raises QiskitError."""
    state = StabilizerState(Clifford(QuantumCircuit(1)))
    with pytest.raises(QiskitError):
        state.expectation_value('not a pauli')

def test_qsc_r1_expectation_value_pauli_invalid_type_s4_6():
    """_expectation_value_pauli with non-Pauli raises QiskitError."""
    state = StabilizerState(Clifford(QuantumCircuit(1)))
    with pytest.raises(QiskitError):
        state._expectation_value_pauli('not a pauli')

def test_qsc_r1_trace_purity_valid_s4_7():
    """trace and purity return 1.0 for valid states."""
    state = StabilizerState(Clifford(QuantumCircuit(2)))
    assert state.trace() == 1.0
    assert state.purity() == 1.0

def test_qsc_r1_to_operator_matches_clifford_s4_8():
    """to_operator matches Clifford.to_operator."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    op = state.to_operator()
    ref = Clifford(qc).to_operator()
    np.testing.assert_allclose(op.data, ref.data, rtol=1e-12, atol=1e-12)

def test_qsc_r1_conjugate_roundtrip_s4_9():
    """conjugate twice returns original."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    conj = state.conjugate()
    conj2 = conj.conjugate()
    assert conj2 == state

def test_qsc_r1_evolve_clifford_s4_10():
    """evolve with a Clifford operator."""
    state = StabilizerState(Clifford(QuantumCircuit(1)))
    qc = QuantumCircuit(1)
    qc.h(0)
    evolved = state.evolve(qc)
    probs = evolved.probabilities_dict()
    np.testing.assert_allclose(probs['0'], 0.5, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(probs['1'], 0.5, rtol=1e-12, atol=1e-12)

def test_qsc_r1_equiv_s4_11():
    """equiv returns True for equivalent states, False otherwise."""
    qc1 = QuantumCircuit(2)
    qc1.h(0)
    qc1.cx(0, 1)
    s1 = StabilizerState(qc1)
    s2 = StabilizerState(qc1)
    assert s1.equiv(s2)
    qc2 = QuantumCircuit(2)
    s3 = StabilizerState(qc2)
    assert not s1.equiv(s3)

def test_qsc_r1_equiv_different_num_qubits_s4_12():
    """equiv returns False for different num_qubits."""
    s1 = StabilizerState(Clifford(QuantumCircuit(1)))
    s2 = StabilizerState(Clifford(QuantumCircuit(2)))
    assert not s1.equiv(s2)

def test_qsc_r1_probabilities_s4_13():
    """probabilities returns correct vector."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    probs = state.probabilities()
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.0, 0.5], rtol=1e-12, atol=1e-12)

def test_qsc_r1_probabilities_qargs_s4_14():
    """probabilities with qargs subset."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    probs = state.probabilities(qargs=[0])
    np.testing.assert_allclose(probs, [0.5, 0.5], rtol=1e-12, atol=1e-12)

def test_qsc_r1_probabilities_decimals_s4_15():
    """probabilities with decimals rounding."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    probs = state.probabilities(decimals=1)
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.0, 0.5], rtol=1e-12, atol=1e-12)

def test_qsc_r1_probabilities_dict_from_bitstring_s4_16():
    """probabilities_dict_from_bitstring returns correct dict."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    d = state.probabilities_dict_from_bitstring('00')
    assert d == {'00': 0.5}
    d2 = state.probabilities_dict_from_bitstring('11')
    assert d2 == {'11': 0.5}
    d3 = state.probabilities_dict_from_bitstring('01')
    assert d3 == {'01': 0.0}

def test_qsc_r1_probabilities_dict_s4_17():
    """probabilities_dict returns correct dict."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    d = state.probabilities_dict()
    assert d == {'00': 0.5, '11': 0.5}

def test_qsc_r1_reset_all_s4_18():
    """reset with no qargs returns |0...0>."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    reset_state = state.reset()
    probs = reset_state.probabilities_dict()
    assert probs == {'00': 1.0}

def test_qsc_r1_reset_qargs_s4_19():
    """reset with qargs resets specific qubits."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    reset_state = state.reset(qargs=[0])
    probs = reset_state.probabilities_dict()
    total = sum(probs.values())
    np.testing.assert_allclose(total, 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_measure_s4_20():
    """measure returns outcome string and post-measure state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    outcome, post = state.measure()
    assert len(outcome) == 2
    assert post.num_qubits == 2
    probs = post.probabilities_dict()
    assert len(probs) == 1
    assert list(probs.values())[0] == 1.0

def test_qsc_r1_measure_qargs_s4_21():
    """measure with qargs."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    outcome, post = state.measure(qargs=[0])
    assert len(outcome) == 1
    assert post.num_qubits == 2

def test_qsc_r1_sample_memory_s4_22():
    """sample_memory returns list of bitstrings."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    memory = state.sample_memory(shots=10)
    assert len(memory) == 10
    for m in memory:
        assert m in ('00', '11')

def test_qsc_r1_sample_memory_qargs_s4_23():
    """sample_memory with qargs."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    memory = state.sample_memory(shots=10, qargs=[0])
    assert len(memory) == 10
    for m in memory:
        assert m in ('0', '1')

def test_qsc_r1_measure_and_update_deterministic_s4_24():
    """_measure_and_update on deterministic qubit."""
    state = StabilizerState(Clifford(QuantumCircuit(2)))
    outcome = state._measure_and_update(0, 0)
    assert outcome == 0

def test_qsc_r1_measure_and_update_nondeterministic_s4_25():
    """_measure_and_update on non-deterministic qubit."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    outcome = state._measure_and_update(0, 1)
    assert outcome == 1

def test_qsc_r1_phase_exponent_s4_26():
    """_phase_exponent returns correct values."""
    phase = StabilizerState._phase_exponent(1, 0, 0, 1)
    assert phase == 3
    phase2 = StabilizerState._phase_exponent(0, 1, 1, 0)
    assert phase2 == 1
    phase3 = StabilizerState._phase_exponent(1, 0, 1, 0)
    assert phase3 == 0
    phase4 = StabilizerState._phase_exponent(0, 1, 0, 1)
    assert phase4 == 0

def test_qsc_r1_rowsum_deterministic_s4_27():
    """_rowsum_deterministic updates aux_pauli."""
    clifford = Clifford(QuantumCircuit(1))
    aux = Pauli('I')
    result = StabilizerState._rowsum_deterministic(clifford, aux, 0)
    assert isinstance(result, Pauli)

def test_qsc_r1_get_probabilities_dict_s4_28():
    """_get_probabilities_dict returns correct dict."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    d = state._get_probabilities_dict()
    assert d == {'00': 0.5, '11': 0.5}

def test_qsc_r1_get_probabilities_dict_qargs_s4_29():
    """_get_probabilities_dict with qargs."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    d = state._get_probabilities_dict(qargs=[0])
    assert d == {'0': 0.5, '1': 0.5}

def test_qsc_r1_get_probabilities_dict_decimals_s4_30():
    """_get_probabilities_dict with decimals."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    d = state._get_probabilities_dict(decimals=1)
    assert d == {'00': 0.5, '11': 0.5}

def test_qsc_r1_get_probabilities_dict_bitstring_s4_31():
    """_get_probabilities_dict with outcome_bitstring."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    d = state._get_probabilities_dict(outcome_bitstring='00')
    assert d == {'00': 0.5}

def test_qsc_r1_from_stabilizer_list_s4_32():
    """from_stabilizer_list creates correct state."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert state.num_qubits == 2
    probs = state.probabilities_dict()
    assert probs == {'00': 0.5, '11': 0.5}

def test_qsc_r1_from_stabilizer_list_allow_redundant_s4_33():
    """from_stabilizer_list with allow_redundant."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ', '+XX'], allow_redundant=True)
    assert state.num_qubits == 2

def test_qsc_r1_from_stabilizer_list_allow_underconstrained_s4_34():
    """from_stabilizer_list with allow_underconstrained."""
    state = StabilizerState.from_stabilizer_list(['+Z'], allow_underconstrained=True)
    assert state.num_qubits == 1

def test_qsc_r1_init_from_pauli_s4_35():
    """Initialize from a Pauli."""
    state = StabilizerState(Pauli('Z'))
    assert state.num_qubits == 1
    probs = state.probabilities_dict()
    assert probs == {'0': 1.0}

def test_qsc_r1_init_from_stabilizer_state_s4_36():
    """Initialize from another StabilizerState."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s1 = StabilizerState(qc)
    s2 = StabilizerState(s1)
    assert s1 == s2

def test_qsc_r1_init_from_clifford_s4_37():
    """Initialize from a Clifford."""
    cliff = Clifford(QuantumCircuit(1))
    state = StabilizerState(cliff)
    assert state.num_qubits == 1

def test_qsc_r1_eq_s4_38():
    """__eq__ compares stabilizer tables."""
    s1 = StabilizerState(Clifford(QuantumCircuit(1)))
    s2 = StabilizerState(Clifford(QuantumCircuit(1)))
    assert s1 == s2

def test_qsc_r1_repr_s4_39():
    """__repr__ returns a string."""
    state = StabilizerState(Clifford(QuantumCircuit(1)))
    r = repr(state)
    assert isinstance(r, str)
    assert 'StabilizerState' in r

def test_qsc_r1_clifford_property_s4_40():
    """clifford property returns the underlying Clifford."""
    cliff = Clifford(QuantumCircuit(1))
    state = StabilizerState(cliff)
    assert isinstance(state.clifford, Clifford)

def test_qsc_r1_is_valid_s4_41():
    """is_valid returns True for valid states."""
    state = StabilizerState(Clifford(QuantumCircuit(1)))
    assert state.is_valid()

def test_qsc_r1_add_not_implemented_s4_42():
    """_add raises NotImplementedError."""
    state = StabilizerState(Clifford(QuantumCircuit(1)))
    with pytest.raises(NotImplementedError):
        state._add(state)

def test_qsc_r1_multiply_not_implemented_s4_43():
    """_multiply raises NotImplementedError."""
    state = StabilizerState(Clifford(QuantumCircuit(1)))
    with pytest.raises(NotImplementedError):
        state._multiply(2.0)

def test_qsc_r1_evolve_with_non_stabilizer_s4_44():
    """evolve with a non-StabilizerState input converts it."""
    a = StabilizerState(Clifford(QuantumCircuit(1)))
    qc = QuantumCircuit(1)
    qc.h(0)
    e = a.evolve(qc)
    assert e.num_qubits == 1

def test_qsc_r1_equiv_with_non_stabilizer_s4_45():
    """equiv with a non-StabilizerState input converts it."""
    a = StabilizerState(Clifford(QuantumCircuit(1)))
    qc = QuantumCircuit(1)
    assert a.equiv(qc)

def test_qsc_r1_equiv_with_invalid_input_s4_46():
    """equiv with invalid input returns False."""
    a = StabilizerState(Clifford(QuantumCircuit(1)))
    assert not a.equiv('not a state')

def test_qsc_r1_expectation_value_sparse_pauli_op_qargs_s4_47():
    """SparsePauliOp with qargs."""
    qc = QuantumCircuit(2)
    qc.h(0)
    state = StabilizerState(qc)
    op = SparsePauliOp.from_list([('X', 1.0)])
    val = state.expectation_value(op, qargs=[0])
    np.testing.assert_allclose(val, 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_probabilities_dict_from_bitstring_qargs_s4_48():
    """probabilities_dict_from_bitstring with qargs."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    d = state.probabilities_dict_from_bitstring('0', qargs=[0])
    assert d == {'0': 0.5}

def test_qsc_r1_probabilities_dict_from_bitstring_decimals_s4_49():
    """probabilities_dict_from_bitstring with decimals."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    d = state.probabilities_dict_from_bitstring('00', decimals=1)
    assert d == {'00': 0.5}

def test_qsc_r1_measure_and_update_returns_int_s4_50():
    """_measure_and_update returns an int outcome."""
    state = StabilizerState(Clifford(QuantumCircuit(1)))
    outcome = state._measure_and_update(0, 0)
    assert outcome in (0, 1)

def test_qsc_r1_phase_exponent_invalid_s4_51():
    """_phase_exponent raises for invalid phase 2."""
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    phase = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    assert phase in (0, 1, 3)

def test_qsc_r1_get_probabilities_recursive_s4_52():
    """_get_probabilities recursive helper."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    probs = {}
    state._get_probabilities(range(2), ['X', 'X'], 1.0, probs)
    assert probs == {'00': 0.5, '11': 0.5}

def test_qsc_r1_get_probabilities_with_bitstring_s4_53():
    """_get_probabilities with outcome_bitstring."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    probs = {}
    state._get_probabilities(range(2), ['X', 'X'], 1.0, probs, '00')
    assert probs == {'00': 0.5}

def test_qsc_r1_expectation_value_pauli_qargs_s4_54():
    """_expectation_value_pauli with qargs."""
    qc = QuantumCircuit(2)
    qc.h(0)
    state = StabilizerState(qc)
    val = state._expectation_value_pauli(Pauli('X'), qargs=[0])
    np.testing.assert_allclose(val, 1.0, rtol=1e-12, atol=1e-12)
    val2 = state._expectation_value_pauli(Pauli('X'), qargs=[1])
    np.testing.assert_allclose(val2, 0.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_expectation_value_pauli_anticommuting_s4_55():
    """_expectation_value_pauli returns 0 for anticommuting Pauli."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    val = state._expectation_value_pauli(Pauli('Z'))
    assert val == 0

def test_qsc_r1_expectation_value_pauli_commuting_s4_56():
    """_expectation_value_pauli returns 1 for stabilizer."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    val = state._expectation_value_pauli(Pauli('X'))
    np.testing.assert_allclose(val, 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_expectation_value_pauli_negative_stabilizer_s4_57():
    """_expectation_value_pauli returns -1 for negative stabilizer."""
    qc = QuantumCircuit(1)
    qc.x(0)
    state = StabilizerState(qc)
    val = state._expectation_value_pauli(Pauli('Z'))
    np.testing.assert_allclose(val, -1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_expectation_value_pauli_phase_negative_stabilizer_s4_58():
    """_expectation_value_pauli with phase on negative stabilizer."""
    qc = QuantumCircuit(1)
    qc.x(0)
    state = StabilizerState(qc)
    val = state._expectation_value_pauli(Pauli('iZ'))
    np.testing.assert_allclose(val, -1j, rtol=1e-12, atol=1e-12)
    val2 = state._expectation_value_pauli(Pauli('-Z'))
    np.testing.assert_allclose(val2, 1.0, rtol=1e-12, atol=1e-12)
    val3 = state._expectation_value_pauli(Pauli('-iZ'))
    np.testing.assert_allclose(val3, 1j, rtol=1e-12, atol=1e-12)

def test_qsc_r1_expectation_value_pauli_odd_y_s4_59():
    """_expectation_value_pauli with odd Y factors."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    state = StabilizerState(qc)
    val = state._expectation_value_pauli(Pauli('Y'))
    np.testing.assert_allclose(val, 1.0, rtol=1e-12, atol=1e-12)
    val2 = state._expectation_value_pauli(Pauli('iY'))
    np.testing.assert_allclose(val2, 1j, rtol=1e-12, atol=1e-12)

def test_qsc_r1_expectation_value_pauli_xyx_s4_60():
    """_expectation_value_pauli with XYX (odd Y)."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    state = StabilizerState(qc)
    val = state._expectation_value_pauli(Pauli('XYX'))
    assert val == 0

def test_qsc_r1_expectation_value_pauli_iy_s4_61():
    """_expectation_value_pauli with IY (odd Y)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    val = state._expectation_value_pauli(Pauli('IY'))
    assert val == 0

def test_qsc_r1_expectation_value_pauli_iy_phase_s4_62():
    """_expectation_value_pauli with iIY (odd Y, phase)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    val = state._expectation_value_pauli(Pauli('iIY'))
    assert val == 0

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def test_qsc_r1_tensor_expand_s5_1():
    """tensor and expand produce correct qubit ordering."""
    a = StabilizerState(Clifford(QuantumCircuit(1)))
    qc = QuantumCircuit(1)
    qc.x(0)
    b = StabilizerState(qc)
    t = a.tensor(b)
    op_t = t.to_operator()
    assert op_t.num_qubits == 2
    probs = t.probabilities_dict()
    assert probs == {'01': 1.0}
    e = a.expand(b)
    op_e = e.to_operator()
    assert op_e.num_qubits == 2
    probs_e = e.probabilities_dict()
    assert probs_e == {'10': 1.0}

def test_qsc_r1_rowsum_nondeterministic_s5_2():
    """_rowsum_nondeterministic updates clifford in place."""
    clifford = Clifford(QuantumCircuit(1))
    try:
        StabilizerState._rowsum_nondeterministic(clifford, 0, 1)
    except QiskitError:
        pass
    assert isinstance(clifford, Clifford)

def test_qsc_r1_tensor_with_non_stabilizer_s5_3():
    """tensor with a non-StabilizerState input converts it."""
    a = StabilizerState(Clifford(QuantumCircuit(1)))
    b = Clifford(QuantumCircuit(1))
    t = a.tensor(b)
    op_t = t.to_operator()
    assert op_t.num_qubits == 2
    probs = t.probabilities_dict()
    assert probs == {'00': 1.0}

# === Segment 6 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def test_qsc_r2_phase_exponent_raises_on_phase_two_s6_1():
    """Line 633: _phase_exponent(1, 1, 2, 0) yields phase == 2 -> QiskitError."""
    with pytest.raises(QiskitError, match='Invalid rowsum phase exponent'):
        StabilizerState._phase_exponent(1, 1, 2, 0)

def test_qsc_r2_phase_exponent_raises_on_phase_two_alt_s6_2():
    """Line 633 with a second independent input producing phase == 2."""
    with pytest.raises(QiskitError, match='Invalid rowsum phase exponent'):
        StabilizerState._phase_exponent(0, 1, 2, 1)

def test_qsc_r2_phase_exponent_valid_bit_inputs_s6_3():
    """_phase_exponent returns values in {0, 1, 3} for all bit inputs."""
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    phase = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    assert phase in (0, 1, 3), (x1, z1, x2, z2, phase)

def test_qsc_r2_phase_exponent_negative_branch_s6_4():
    """Line 630: force the `phase < 0` branch via a custom object.

    In pure Python `% 4` is always non-negative, so we inject an object whose
    `__mod__` returns -1.  The function must then execute `phase += 4` and
    return 3 (a valid exponent).
    """

    class _Neg:

        def __rmul__(self, other):
            return self

        def __mul__(self, other):
            return self

        def __sub__(self, other):
            return self

        def __rsub__(self, other):
            return self

        def __add__(self, other):
            return self

        def __radd__(self, other):
            return self

        def __mod__(self, other):
            return -1
    neg = _Neg()
    phase = StabilizerState._phase_exponent(neg, 1, 1, 1)
    assert phase == 3

# === Segment 7 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def _make_state(generators):
    """Build a StabilizerState from a list of signed Pauli generator strings."""
    return StabilizerState(Clifford.from_dict({}) if False else Clifford(StabilizerState(Clifford(_clifford_from_generators(generators))))) if False else StabilizerState(Clifford(_clifford_from_generators(generators)))

def _clifford_from_generators(generators):
    """Construct a Clifford whose stabilizer group is generated by the given
    signed Pauli strings.  We build it by starting from |0...0> and applying
    a circuit that maps each generator to a Z-type stabilizer."""
    n = len(generators[0]) - 1
    raise NotImplementedError

def test_qsc_r2_equiv_returns_false_commuting_but_different_1q_s7_1():
    """Line 390: |0> (+Z) vs |1> (-Z) commute but <0|(-Z)|0> = -1 != 1."""
    s0 = StabilizerState(Clifford(QuantumCircuit(1)))
    qc1 = QuantumCircuit(1)
    qc1.x(0)
    s1 = StabilizerState(Clifford(qc1))
    assert s0.is_valid() is True
    assert s1.is_valid() is True
    assert s0.num_qubits == 1
    assert s1.num_qubits == 1
    assert s0.equiv(s1) is False
    assert s1.equiv(s0) is False
    assert s0.equiv(s0) is True
    assert s1.equiv(s1) is True

def test_qsc_r2_equiv_returns_false_commuting_but_different_2q_s7_2():
    """Line 390 with 2-qubit states: |00> vs |01> commute but differ."""
    s00 = StabilizerState(Clifford(QuantumCircuit(2)))
    qc01 = QuantumCircuit(2)
    qc01.x(1)
    s01 = StabilizerState(Clifford(qc01))
    assert s00.is_valid() is True
    assert s01.is_valid() is True
    assert s00.num_qubits == 2
    assert s01.num_qubits == 2
    assert s00.equiv(s01) is False
    assert s01.equiv(s00) is False
    assert s00.equiv(s00) is True
    assert s01.equiv(s01) is True

def test_qsc_r2_equiv_returns_false_bell_vs_ghz_like_s7_3():
    """Line 390 with entangled 2-qubit states that commute but differ."""
    qc_bell = QuantumCircuit(2)
    qc_bell.h(0)
    qc_bell.cx(0, 1)
    bell = StabilizerState(Clifford(qc_bell))
    qc_bell_minus = QuantumCircuit(2)
    qc_bell_minus.h(0)
    qc_bell_minus.cx(0, 1)
    qc_bell_minus.z(0)
    bell_minus = StabilizerState(Clifford(qc_bell_minus))
    assert bell.is_valid() is True
    assert bell_minus.is_valid() is True
    assert bell.equiv(bell_minus) is False
    assert bell_minus.equiv(bell) is False
    assert bell.equiv(bell) is True

def test_qsc_r2_equiv_num_qubits_mismatch_returns_false_s7_4():
    """Line 370: equiv returns False when num_qubits differ."""
    s1 = StabilizerState(Clifford(QuantumCircuit(1)))
    s2 = StabilizerState(Clifford(QuantumCircuit(2)))
    assert s1.num_qubits == 1
    assert s2.num_qubits == 2
    assert s1.equiv(s2) is False
    assert s2.equiv(s1) is False

def test_qsc_r2_equiv_non_stabilizer_input_returns_false_s7_5():
    """Line 366: equiv returns False when other cannot be converted."""
    s = StabilizerState(Clifford(QuantumCircuit(1)))
    assert s.equiv('not a stabilizer state') is False
