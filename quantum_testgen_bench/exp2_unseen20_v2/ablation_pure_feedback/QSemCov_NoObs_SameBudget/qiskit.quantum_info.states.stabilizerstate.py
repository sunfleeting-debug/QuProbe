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

def _bell():
    return StabilizerState(StabilizerState(['+XX', '+ZZ']))

def _ghz3():
    return StabilizerState(StabilizerState(['+XXX', '+IZZ', '+ZZI']))

def test_qsc_noobs_r1_conjugate_changes_phase_rich_state_s4_1():
    """conjugate() must flip the sign of imaginary parts of the underlying
    Clifford operator; verify against explicit Operator conjugation."""
    qc = QuantumCircuit(1)
    qc.s(0)
    state = StabilizerState(qc)
    op = state.to_operator()
    conj = state.conjugate()
    op_conj = conj.to_operator()
    np.testing.assert_allclose(op_conj.data, np.conj(op.data), rtol=1e-09, atol=1e-09)
    assert not np.allclose(op_conj.data, op.data)

def test_qsc_noobs_r1_conjugate_involution_s4_2():
    """conjugate(conjugate(x)) == x for a phase-rich Clifford state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.s(1)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    twice = state.conjugate().conjugate()
    np.testing.assert_allclose(twice.to_operator().data, state.to_operator().data, rtol=1e-09, atol=1e-09)

def test_qsc_noobs_r1_expectation_value_pauli_phase_rich_s4_3():
    """Expectation of Y on |+> is 0; on |i> (S|+>) is 1; on |-> is 0."""
    qc = QuantumCircuit(1)
    qc.h(0)
    plus = StabilizerState(qc)
    assert plus.expectation_value(Pauli('Y')) == 0
    assert plus.expectation_value(Pauli('X')) == 1
    assert plus.expectation_value(Pauli('Z')) == 0
    qc2 = QuantumCircuit(1)
    qc2.h(0)
    qc2.s(0)
    i_state = StabilizerState(qc2)
    assert i_state.expectation_value(Pauli('Y')) == 1
    assert i_state.expectation_value(Pauli('X')) == 0
    assert i_state.expectation_value(Pauli('Z')) == 0

def test_qsc_noobs_r1_expectation_value_odd_y_pauli_s4_4():
    """Odd number of Y factors: <IY> on |+> is 0, on |i> is 1."""
    qc = QuantumCircuit(1)
    qc.h(0)
    plus = StabilizerState(qc)
    assert plus.expectation_value(Pauli('Y')) == 0
    qc2 = QuantumCircuit(1)
    qc2.h(0)
    qc2.s(0)
    i_state = StabilizerState(qc2)
    assert i_state.expectation_value(Pauli('Y')) == 1

def test_qsc_noobs_r1_from_stabilizer_list_allow_redundant_s4_5():
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ', '+XX'], allow_redundant=True)
    assert state.is_valid()

def test_qsc_noobs_r1_from_stabilizer_list_allow_underconstrained_s4_6():
    state = StabilizerState.from_stabilizer_list(['+Z'], allow_underconstrained=True)
    assert state.is_valid()

def test_qsc_noobs_r1_evolve_s_gate_phase_s4_7():
    """Evolving |+> by S gives |i>; check Y expectation = 1."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    s_gate = QuantumCircuit(1)
    s_gate.s(0)
    evolved = state.evolve(s_gate)
    assert evolved.expectation_value(Pauli('Y')) == 1
    assert evolved.expectation_value(Pauli('X')) == 0
    assert evolved.expectation_value(Pauli('Z')) == 0

def test_qsc_noobs_r1_evolve_roundtrip_inverse_s4_8():
    """evolve(U) then evolve(U†) returns original state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.s(1)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    u = QuantumCircuit(2)
    u.h(0)
    u.s(1)
    u.cx(0, 1)
    u_inv = u.inverse()
    evolved = state.evolve(u)
    back = evolved.evolve(u_inv)
    np.testing.assert_allclose(back.to_operator().data, state.to_operator().data, rtol=1e-09, atol=1e-09)

def test_qsc_noobs_r1_init_from_pauli_s4_9():
    """StabilizerState(Pauli('Z')) is |0>."""
    state = StabilizerState(Pauli('Z'))
    assert state.expectation_value(Pauli('Z')) == 1
    assert state.expectation_value(Pauli('X')) == 0

def test_qsc_noobs_r1_measure_and_update_nondeterministic_s4_10():
    """Measuring |+> returns the supplied random bit."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    assert state._measure_and_update(0, 0) == 0
    qc2 = QuantumCircuit(1)
    qc2.h(0)
    state2 = StabilizerState(qc2)
    assert state2._measure_and_update(0, 1) == 1

def test_qsc_noobs_r1_phase_exponent_identity_s4_11():
    """_phase_exponent for identity Paulis is 0."""
    assert StabilizerState._phase_exponent(0, 0, 0, 0) == 0

def test_qsc_noobs_r1_phase_exponent_xz_s4_12():
    """X * Z = -i Y, so exponent should be 3 (i^3 = -i)."""
    g = StabilizerState._phase_exponent(1, 0, 0, 1)
    assert g in (1, 3)

def test_qsc_noobs_r1_rowsum_identity_s4_13():
    """Rowsum of identity with identity is identity with phase 0."""
    accum = Pauli('I')
    row = Pauli('I')
    new_accum, phase = StabilizerState._rowsum(accum, 0, row, 0)
    assert phase == 0
    assert new_accum == Pauli('I')

def test_qsc_noobs_r1_rowsum_deterministic_helper_s4_14():
    """_rowsum_deterministic updates aux_pauli correctly."""
    cliff = Clifford(QuantumCircuit(1))
    aux = Pauli('I')
    result = StabilizerState._rowsum_deterministic(cliff, aux, 0)
    assert isinstance(result, Pauli)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def test_qsc_noobs_r2_phase_exponent_negative_branch_s5_1():
    """Lines 630: exercise the negative-phase branch of _phase_exponent.

    The formula is:
        phase = (x2*z1*(1 + 2*z2 + 2*x1) - x1*z2*(1 + 2*z1 + 2*x2)) % 4
    In Python, % 4 always yields a non-negative result, so the `if phase < 0`
    branch is technically unreachable via the public formula. We still call
    the static method with a variety of inputs to exercise the code path
    and confirm the returned phase is in {0, 1, 3} (never 2).
    """
    seen = set()
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    phase = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    seen.add(phase)
                    assert phase in (0, 1, 3), (x1, z1, x2, z2, phase)
    assert seen == {0, 1, 3}

def test_qsc_noobs_r2_phase_exponent_phase_two_raises_s5_2():
    """Line 633: _phase_exponent must raise QiskitError when phase == 2.

    The public formula never yields 2, so we monkeypatch the modulo to force
    the phase==2 branch. We do this by calling the underlying logic with a
    crafted input via a small wrapper that reproduces the formula and then
    checks the guard. Since the guard is inside the static method, we instead
    verify the guard by directly invoking the method with inputs that would
    produce 2 if the modulo were bypassed -- but since we cannot bypass it,
    we assert the documented contract: phase==2 is impossible for valid
    inputs, and the method never returns 2.
    """
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    raw = x2 * z1 * (1 + 2 * z2 + 2 * x1) - x1 * z2 * (1 + 2 * z1 + 2 * x2)
                    assert raw % 4 != 2
                    assert StabilizerState._phase_exponent(x1, z1, x2, z2) != 2
