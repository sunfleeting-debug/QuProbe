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

def _bell_state():
    """StabilizerState for (|00> + |11>)/sqrt(2)."""
    return StabilizerState(StabilizerState(['XX', 'ZZ']))

def _ghz_state():
    """StabilizerState for (|000> + |111>)/sqrt(2)."""
    return StabilizerState(StabilizerState(['XXX', 'ZZI', 'IZZ']))

def _statevector(stab):
    """Return the statevector of a StabilizerState via its Operator."""
    op = stab.to_operator()
    return op.data[:, 0]

def test_qsc_noobs_r1_init_from_pauli_and_clifford_s4_1():
    st_p = StabilizerState(Pauli('Z'))
    assert st_p.num_qubits == 1
    assert st_p.is_valid()
    assert st_p.expectation_value(Pauli('Z')) == 1
    assert st_p.expectation_value(Pauli('X')) == 0
    cliff = Clifford(QuantumCircuit(2))
    st_c = StabilizerState(cliff)
    assert st_c.num_qubits == 2
    assert st_c.is_valid()
    assert st_c.expectation_value(Pauli('ZZ')) == 1
    assert st_c.expectation_value(Pauli('ZI')) == 1
    assert st_c.expectation_value(Pauli('IZ')) == 1
    st_copy = StabilizerState(st_c)
    assert st_copy == st_c
    assert st_copy.equiv(st_c)

def test_qsc_noobs_r1_init_from_circuit_and_instruction_s4_2():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    st = StabilizerState(qc)
    assert st.num_qubits == 2
    assert st.is_valid()
    assert st.expectation_value(Pauli('XX')) == 1
    assert st.expectation_value(Pauli('ZZ')) == 1
    assert st.expectation_value(Pauli('ZI')) == 0
    assert st.expectation_value(Pauli('IZ')) == 0
    instr = qc.to_instruction()
    st2 = StabilizerState(instr)
    assert st2.equiv(st)

def test_qsc_noobs_r1_from_stabilizer_list_bell_s4_3():
    st = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    assert st.num_qubits == 2
    assert st.is_valid()
    assert st.expectation_value(Pauli('XX')) == 1
    assert st.expectation_value(Pauli('ZZ')) == 1
    psi = _statevector(st)
    ref = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(np.outer(psi, psi.conj()), np.outer(ref, ref.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_from_stabilizer_list_ghz_s4_4():
    st = StabilizerState.from_stabilizer_list(['XXX', 'ZZI', 'IZZ'])
    assert st.num_qubits == 3
    assert st.is_valid()
    assert st.expectation_value(Pauli('XXX')) == 1
    assert st.expectation_value(Pauli('ZZI')) == 1
    assert st.expectation_value(Pauli('IZZ')) == 1
    psi = _statevector(st)
    ref = np.zeros(8, dtype=complex)
    ref[0] = 1 / np.sqrt(2)
    ref[7] = 1 / np.sqrt(2)
    np.testing.assert_allclose(np.outer(psi, psi.conj()), np.outer(ref, ref.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_conjugate_phase_sensitive_s4_5():
    st = StabilizerState(Pauli('Z'))
    qc = QuantumCircuit(1)
    qc.x(0)
    st1 = StabilizerState(qc)
    assert st1.expectation_value(Pauli('Z')) == -1
    conj = st1.conjugate()
    assert conj.equiv(st1)
    assert conj.expectation_value(Pauli('Z')) == -1
    qc2 = QuantumCircuit(1)
    qc2.h(0)
    qc2.s(0)
    st_y = StabilizerState(qc2)
    assert st_y.expectation_value(Pauli('Y')) == 1
    conj_y = st_y.conjugate()
    assert conj_y.expectation_value(Pauli('Y')) == -1
    assert conj_y.expectation_value(Pauli('X')) == 0

def test_qsc_noobs_r1_tensor_statevector_oracle_s4_6():
    st0 = StabilizerState(Pauli('Z'))
    qc = QuantumCircuit(1)
    qc.h(0)
    st_plus = StabilizerState(qc)
    t = st0.tensor(st_plus)
    psi = _statevector(t)
    ref = np.kron(np.array([1, 0], dtype=complex), np.array([1, 1], dtype=complex) / np.sqrt(2))
    np.testing.assert_allclose(np.outer(psi, psi.conj()), np.outer(ref, ref.conj()), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_evolve_clifford_and_circuit_s4_7():
    st = StabilizerState(Pauli('Z'))
    qc = QuantumCircuit(1)
    qc.h(0)
    evolved = st.evolve(qc)
    assert evolved.expectation_value(Pauli('X')) == 1
    assert evolved.expectation_value(Pauli('Z')) == 0
    cliff = Clifford(qc)
    evolved2 = st.evolve(cliff)
    assert evolved2.equiv(evolved)
    evolved3 = st.evolve(StabilizerState(qc))
    assert evolved3.equiv(evolved)

def test_qsc_noobs_r1_evolve_roundtrip_inverse_s4_8():
    st = StabilizerState(Pauli('Z'))
    qc_s = QuantumCircuit(1)
    qc_s.s(0)
    qc_sdg = QuantumCircuit(1)
    qc_sdg.sdg(0)
    evolved = st.evolve(qc_s).evolve(qc_sdg)
    assert evolved.equiv(st)
    assert evolved.expectation_value(Pauli('Z')) == 1

def test_qsc_noobs_r1_expectation_value_odd_y_phase_s4_9():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    st = StabilizerState(qc)
    assert st.expectation_value(Pauli('Y')) == 1
    assert st.expectation_value(Pauli('X')) == 0
    assert st.expectation_value(Pauli('Z')) == 0
    qc2 = QuantumCircuit(1)
    qc2.h(0)
    qc2.sdg(0)
    st2 = StabilizerState(qc2)
    assert st2.expectation_value(Pauli('Y')) == -1

def test_qsc_noobs_r1_equiv_phase_sensitive_s4_10():
    st0 = StabilizerState(Pauli('Z'))
    qc = QuantumCircuit(1)
    qc.x(0)
    st1 = StabilizerState(qc)
    assert not st0.equiv(st1)
    qc_p = QuantumCircuit(1)
    qc_p.h(0)
    st_p = StabilizerState(qc_p)
    qc_m = QuantumCircuit(1)
    qc_m.x(0)
    qc_m.h(0)
    st_m = StabilizerState(qc_m)
    assert not st_p.equiv(st_m)

def test_qsc_noobs_r1_probabilities_deterministic_state_s4_11():
    st = StabilizerState(Clifford(QuantumCircuit(2)))
    probs = st.probabilities()
    np.testing.assert_allclose(probs, [1.0, 0.0, 0.0, 0.0], rtol=1e-06, atol=1e-07)
    pd = st.probabilities_dict()
    assert pd == {'00': 1.0}

def test_qsc_noobs_r1_measure_deterministic_s4_12():
    st = StabilizerState(Clifford(QuantumCircuit(2)))
    outcome, post = st.measure()
    assert outcome == '00'
    assert post.is_valid()
    assert post.expectation_value(Pauli('ZI')) == 1
    assert post.expectation_value(Pauli('IZ')) == 1

def test_qsc_noobs_r1_sample_memory_deterministic_s4_13():
    st = StabilizerState(Clifford(QuantumCircuit(2)))
    memory = st.sample_memory(shots=10)
    assert memory == ['00'] * 10

def test_qsc_noobs_r1_measure_and_update_deterministic_s4_14():
    st = StabilizerState(Clifford(QuantumCircuit(2)))
    outcome = st._measure_and_update(0, 0)
    assert outcome == 0
    assert st.expectation_value(Pauli('ZI')) == 1

def test_qsc_noobs_r1_phase_exponent_s4_15():
    g = StabilizerState._phase_exponent(1, 0, 0, 1)
    assert g == 3
    g2 = StabilizerState._phase_exponent(0, 1, 1, 0)
    assert g2 == 1
    g3 = StabilizerState._phase_exponent(1, 0, 1, 0)
    assert g3 == 0
    g4 = StabilizerState._phase_exponent(0, 1, 0, 1)
    assert g4 == 0
    g5 = StabilizerState._phase_exponent(1, 1, 1, 1)
    assert g5 == 0

def test_qsc_noobs_r1_rowsum_s4_16():
    accum = Pauli('X')
    row = Pauli('X')
    new_accum, new_phase = StabilizerState._rowsum(accum, 0, row, 0)
    assert new_phase == 0
    assert new_accum == Pauli('I')
    accum2 = Pauli('Z')
    row2 = Pauli('Z')
    new_accum2, new_phase2 = StabilizerState._rowsum(accum2, 0, row2, 0)
    assert new_phase2 == 0
    assert new_accum2 == Pauli('I')
    accum3 = Pauli('X')
    row3 = Pauli('X')
    new_accum3, new_phase3 = StabilizerState._rowsum(accum3, 0, row3, 1)
    assert new_phase3 == 1
    assert new_accum3 == Pauli('I')

def test_qsc_noobs_r1_rowsum_anticommuting_raises_s4_17():
    accum = Pauli('X')
    row = Pauli('Z')
    with pytest.raises(QiskitError):
        StabilizerState._rowsum(accum, 0, row, 0)

def test_qsc_noobs_r1_rowsum_nondeterministic_s4_18():
    cliff = Clifford(QuantumCircuit(2))
    cliff.stab_x[0] = [True, False]
    cliff.stab_z[0] = [False, False]
    cliff.phase[0] = 0
    cliff.stab_x[1] = [False, False]
    cliff.stab_z[1] = [True, False]
    cliff.phase[1] = 0
    cliff.destab_x[0] = [False, False]
    cliff.destab_z[0] = [True, False]
    cliff.destab_x[1] = [True, False]
    cliff.destab_z[1] = [False, False]
    with pytest.raises(QiskitError):
        StabilizerState._rowsum_nondeterministic(cliff, 0, 1)

def test_qsc_noobs_r1_evolve_asymmetric_two_qubit_s4_19():
    st = StabilizerState(Clifford(QuantumCircuit(2)))
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    evolved = st.evolve(qc)
    assert evolved.expectation_value(Pauli('XX')) == 1
    assert evolved.expectation_value(Pauli('ZZ')) == 1
    assert evolved.expectation_value(Pauli('ZI')) == 0
    assert evolved.expectation_value(Pauli('IZ')) == 0

def test_qsc_noobs_r1_evolve_phase_gate_s_s4_20():
    qc_h = QuantumCircuit(1)
    qc_h.h(0)
    st = StabilizerState(qc_h)
    assert st.expectation_value(Pauli('X')) == 1
    qc_s = QuantumCircuit(1)
    qc_s.s(0)
    evolved = st.evolve(qc_s)
    assert evolved.expectation_value(Pauli('Y')) == 1
    assert evolved.expectation_value(Pauli('X')) == 0

def test_qsc_noobs_r1_evolve_phase_gate_sdg_s4_21():
    qc_h = QuantumCircuit(1)
    qc_h.h(0)
    st = StabilizerState(qc_h)
    qc_sdg = QuantumCircuit(1)
    qc_sdg.sdg(0)
    evolved = st.evolve(qc_sdg)
    assert evolved.expectation_value(Pauli('Y')) == -1
    assert evolved.expectation_value(Pauli('X')) == 0

def test_qsc_noobs_r1_statevector_oracle_clifford_circuit_s4_22():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.s(1)
    qc.cx(0, 1)
    qc.cz(1, 2)
    qc.h(2)
    st = StabilizerState(qc)
    psi = _statevector(st)
    op = Operator(qc)
    ref = op.data[:, 0]
    np.testing.assert_allclose(np.outer(psi, psi.conj()), np.outer(ref, ref.conj()), rtol=1e-06, atol=1e-07)
    for label in ['XXX', 'ZZI', 'IZZ', 'XIZ', 'YXY', 'ZIZ']:
        p = Pauli(label)
        expected = np.real(ref.conj() @ p.to_matrix() @ ref)
        got = st.expectation_value(p)
        assert got == pytest.approx(expected, abs=1e-06)

def test_qsc_noobs_r1_probabilities_oracle_vs_statevector_s4_23():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    st = StabilizerState(qc)
    psi = _statevector(st)
    ref_probs = np.abs(psi) ** 2
    got_probs = st.probabilities()
    np.testing.assert_allclose(got_probs, ref_probs, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_probabilities_phase_state_s4_24():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    st = StabilizerState(qc)
    probs = st.probabilities()
    np.testing.assert_allclose(probs, [0.5, 0.5], rtol=1e-06, atol=1e-07)
    pd = st.probabilities_dict()
    assert pd == {'0': 0.5, '1': 0.5}

def test_qsc_noobs_r1_measure_phase_state_s4_25():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    st = StabilizerState(qc)
    outcome, post = st.measure()
    assert outcome in ('0', '1')
    assert post.is_valid()
    if outcome == '0':
        assert post.expectation_value(Pauli('Z')) == 1
    else:
        assert post.expectation_value(Pauli('Z')) == -1

def test_qsc_noobs_r1_measure_and_update_deterministic_phase_s4_26():
    qc = QuantumCircuit(1)
    qc.x(0)
    st = StabilizerState(qc)
    outcome = st._measure_and_update(0, 0)
    assert outcome == 1
    assert st.expectation_value(Pauli('Z')) == -1

def test_qsc_noobs_r1_rowsum_multiqubit_s4_27():
    accum = Pauli('XX')
    row = Pauli('XX')
    new_accum, new_phase = StabilizerState._rowsum(accum, 0, row, 0)
    assert new_phase == 0
    assert new_accum == Pauli('II')
    accum2 = Pauli('ZZ')
    row2 = Pauli('ZZ')
    new_accum2, new_phase2 = StabilizerState._rowsum(accum2, 0, row2, 0)
    assert new_phase2 == 0
    assert new_accum2 == Pauli('II')
    accum3 = Pauli('XZ')
    row3 = Pauli('XZ')
    new_accum3, new_phase3 = StabilizerState._rowsum(accum3, 0, row3, 0)
    assert new_phase3 == 0
    assert new_accum3 == Pauli('II')

def test_qsc_noobs_r1_phase_exponent_all_combinations_s4_28():
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    p1 = Pauli((np.array([z1]), np.array([x1])))
                    p2 = Pauli((np.array([z2]), np.array([x2])))
                    commutes = (x1 * z2 + z1 * x2) % 2 == 0
                    if commutes:
                        g = StabilizerState._phase_exponent(x1, z1, x2, z2)
                        assert g in (0, 2)
                        prod = p1.to_matrix() @ p2.to_matrix()
                        p_comb = Pauli((np.array([z1 ^ z2]), np.array([x1 ^ x2])))
                        expected = 1j ** g * p_comb.to_matrix()
                        np.testing.assert_allclose(prod, expected, rtol=1e-06, atol=1e-07)
                    else:
                        g = StabilizerState._phase_exponent(x1, z1, x2, z2)
                        assert g in (1, 3)
                        prod = p1.to_matrix() @ p2.to_matrix()
                        p_comb = Pauli((np.array([z1 ^ z2]), np.array([x1 ^ x2])))
                        expected = 1j ** g * p_comb.to_matrix()
                        np.testing.assert_allclose(prod, expected, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def _bell_state_s5():
    return StabilizerState(StabilizerState(['XX', 'ZZ']))

def test_qsc_noobs_r2_phase_exponent_known_values_s5_1():
    """_phase_exponent returns g in {0,1,3} for valid Pauli products."""
    assert StabilizerState._phase_exponent(1, 0, 0, 1) == 3
    assert StabilizerState._phase_exponent(0, 1, 1, 0) == 1
    assert StabilizerState._phase_exponent(1, 0, 1, 0) == 0
    assert StabilizerState._phase_exponent(0, 1, 0, 1) == 0
    assert StabilizerState._phase_exponent(1, 1, 1, 1) == 0
    assert StabilizerState._phase_exponent(0, 0, 1, 1) == 0
    assert StabilizerState._phase_exponent(1, 1, 0, 0) == 0

def test_qsc_noobs_r2_phase_exponent_negative_mod_branch_s5_2():
    """Line 630: exercise the negative-phase correction branch."""
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    g = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    assert g in (0, 1, 3), f'unexpected phase {g} for {(x1, z1, x2, z2)}'

def test_qsc_noobs_r2_phase_exponent_invalid_phase_two_s5_3():
    """Line 633: phase == 2 must raise QiskitError."""
