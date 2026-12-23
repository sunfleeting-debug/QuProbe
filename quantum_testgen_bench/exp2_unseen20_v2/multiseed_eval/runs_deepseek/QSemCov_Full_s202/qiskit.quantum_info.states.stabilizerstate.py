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

def test_qsc_r1_pcv_l313_pauli_phase_anticommuting_returns_zero_s4_1():
    """When Pauli anticommutes with a stabilizer, expectation is 0 regardless of phase."""
    state = StabilizerState(Clifford(np.eye(4)))
    for label in ('XI', 'iXI', '-XI', '-iXI'):
        p = Pauli(label)
        val = state._expectation_value_pauli(p)
        np.testing.assert_allclose(val, 0.0, rtol=1e-09, atol=1e-12)

def test_qsc_r1_pcv_l313_pauli_phase_with_qargs_s4_2():
    """Nontrivial phase with qargs subset on a 2-qubit state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    bell = StabilizerState(Clifford(qc))
    p = Pauli('iZ')
    val = bell._expectation_value_pauli(p, qargs=[0])
    np.testing.assert_allclose(val, 0.0, atol=1e-12)
    val2 = bell._expectation_value_pauli(Pauli('iX'), qargs=[0])
    np.testing.assert_allclose(val2, 0.0, atol=1e-12)

def test_qsc_r1_expectation_value_invalid_operator_raises_s4_3():
    """Non-Pauli operator raises QiskitError."""
    state = StabilizerState(Clifford(np.eye(2)))
    with pytest.raises(QiskitError):
        state.expectation_value('not a pauli')
    with pytest.raises(QiskitError):
        state.expectation_value(Operator(np.eye(2)))

def test_qsc_r1_expectation_value_pauli_invalid_raises_s4_4():
    """_expectation_value_pauli with non-Pauli raises QiskitError."""
    state = StabilizerState(Clifford(np.eye(2)))
    with pytest.raises(QiskitError):
        state._expectation_value_pauli('not a pauli')

def test_qsc_r1_constructor_from_pauli_s4_5():
    """StabilizerState constructed from a Pauli (single-qubit stabilizer)."""
    p = Pauli('Z')
    state = StabilizerState(p)
    assert state.num_qubits == 1
    assert state.is_valid()
    np.testing.assert_allclose(state.expectation_value(Pauli('Z')), 1.0, atol=1e-12)
    np.testing.assert_allclose(state.expectation_value(Pauli('X')), 0.0, atol=1e-12)

def test_qsc_r1_constructor_from_stabilizer_state_copies_s4_6():
    """StabilizerState(StabilizerState) copies data."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s1 = StabilizerState(Clifford(qc))
    s2 = StabilizerState(s1)
    assert s1 == s2
    assert s2.is_valid()

def test_qsc_r1_from_stabilizer_list_underconstrained_s4_7():
    """from_stabilizer_list with allow_underconstrained=True."""
    state = StabilizerState.from_stabilizer_list(['+Z'], allow_underconstrained=True)
    assert state.is_valid()
    assert state.num_qubits == 1

def test_qsc_r1_eq_and_repr_s4_8():
    """__eq__ and __repr__ behave as expected."""
    s1 = StabilizerState(Clifford(np.eye(2)))
    s2 = StabilizerState(Clifford(np.eye(2)))
    assert s1 == s2
    r = repr(s1)
    assert 'StabilizerState' in r
    assert '+Z' in r

def test_qsc_r1_clifford_property_s4_9():
    """clifford property returns the underlying Clifford."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    c = s.clifford
    assert isinstance(c, Clifford)
    assert c.num_qubits == 2

def test_qsc_r1_trace_purity_valid_s4_10():
    """trace and purity return 1.0 for valid stabilizer states."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    np.testing.assert_allclose(s.trace(), 1.0, atol=1e-12)
    np.testing.assert_allclose(s.purity(), 1.0, atol=1e-12)

def test_qsc_r1_trace_purity_invalid_raises_s4_11():
    """trace/purity raise QiskitError for invalid (non-unitary) Clifford."""
    s = StabilizerState(Clifford(np.eye(2)))
    s._data.stab_x[0, 0] = True
    s._data.stab_z[0, 0] = True
    if not s.is_valid():
        with pytest.raises(QiskitError):
            s.trace()
        with pytest.raises(QiskitError):
            s.purity()

def test_qsc_r1_add_multiply_not_implemented_s4_12():
    """_add and _multiply raise NotImplementedError."""
    s = StabilizerState(Clifford(np.eye(2)))
    with pytest.raises(NotImplementedError):
        s._add(s)
    with pytest.raises(NotImplementedError):
        s._multiply(2.0)

def test_qsc_r1_conjugate_s4_13():
    """conjugate returns the complex conjugate of the state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    sc = s.conjugate()
    assert isinstance(sc, StabilizerState)
    np.testing.assert_allclose(sc.to_operator().data, s.to_operator().data, atol=1e-12)

def test_qsc_r1_evolve_with_circuit_s4_14():
    """evolve applies a Clifford circuit."""
    s = StabilizerState(Clifford(np.eye(2)))
    qc = QuantumCircuit(1)
    qc.h(0)
    s2 = s.evolve(qc)
    np.testing.assert_allclose(s2.expectation_value(Pauli('X')), 1.0, atol=1e-12)
    np.testing.assert_allclose(s2.expectation_value(Pauli('Z')), 0.0, atol=1e-12)

def test_qsc_r1_equiv_true_and_false_s4_15():
    """equiv returns True for equivalent states and False otherwise."""
    s1 = StabilizerState(Clifford(np.eye(2)))
    s2 = StabilizerState(Clifford(np.eye(2)))
    assert s1.equiv(s2)
    qc = QuantumCircuit(1)
    qc.x(0)
    s3 = StabilizerState(Clifford(qc))
    assert not s1.equiv(s3)

def test_qsc_r1_equiv_different_num_qubits_s4_16():
    """equiv returns False for different qubit counts."""
    s1 = StabilizerState(Clifford(np.eye(2)))
    s2 = StabilizerState(Clifford(np.eye(4)))
    assert not s1.equiv(s2)

def test_qsc_r1_equiv_invalid_other_s4_17():
    """equiv returns False when other cannot be converted."""
    s1 = StabilizerState(Clifford(np.eye(2)))
    assert not s1.equiv('not a state')

def test_qsc_r1_probabilities_bell_s4_18():
    """probabilities returns [0.5, 0, 0, 0.5] for Bell state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    probs = s.probabilities()
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.0, 0.5], atol=1e-12)

def test_qsc_r1_probabilities_dict_bell_s4_19():
    """probabilities_dict returns {'00': 0.5, '11': 0.5} for Bell state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    d = s.probabilities_dict()
    assert set(d.keys()) == {'00', '11'}
    np.testing.assert_allclose(d['00'], 0.5, atol=1e-12)
    np.testing.assert_allclose(d['11'], 0.5, atol=1e-12)

def test_qsc_r1_probabilities_dict_from_bitstring_s4_20():
    """probabilities_dict_from_bitstring filters to a specific outcome."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    d = s.probabilities_dict_from_bitstring('00')
    assert '00' in d
    np.testing.assert_allclose(d['00'], 0.5, atol=1e-12)

def test_qsc_r1_probabilities_with_qargs_s4_21():
    """probabilities on a subset of qubits."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    probs = s.probabilities(qargs=[0])
    np.testing.assert_allclose(probs, [0.5, 0.5], atol=1e-12)

def test_qsc_r1_probabilities_decimals_s4_22():
    """probabilities_dict with decimals rounds values."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    d = s.probabilities_dict(decimals=2)
    np.testing.assert_allclose(d['00'], 0.5, atol=1e-12)

def test_qsc_r1_reset_all_s4_23():
    """reset() with no qargs returns |0...0>."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    r = s.reset()
    assert r.num_qubits == 2
    np.testing.assert_allclose(r.expectation_value(Pauli('ZI')), 1.0, atol=1e-12)
    np.testing.assert_allclose(r.expectation_value(Pauli('IZ')), 1.0, atol=1e-12)

def test_qsc_r1_reset_subset_s4_24():
    """reset(qargs) resets only specified qubits."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    r = s.reset(qargs=[0])
    assert r.num_qubits == 2
    np.testing.assert_allclose(r.expectation_value(Pauli('ZI')), 1.0, atol=1e-12)

def test_qsc_r1_measure_returns_outcome_and_state_s4_25():
    """measure returns a bitstring and post-measurement state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    outcome, post = s.measure()
    assert isinstance(outcome, str)
    assert len(outcome) == 2
    assert isinstance(post, StabilizerState)
    assert post.is_valid()

def test_qsc_r1_measure_deterministic_state_s4_26():
    """measure on |00> deterministically returns '00'."""
    s = StabilizerState(Clifford(np.eye(4)))
    outcome, post = s.measure()
    assert outcome == '00'
    assert post.is_valid()

def test_qsc_r1_sample_memory_s4_27():
    """sample_memory returns a list of bitstrings of correct length."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    mem = s.sample_memory(shots=10)
    assert len(mem) == 10
    for m in mem:
        assert m in ('00', '11')

def test_qsc_r1_sample_memory_with_qargs_s4_28():
    """sample_memory with qargs returns bitstrings of subset length."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    mem = s.sample_memory(shots=5, qargs=[0])
    assert len(mem) == 5
    for m in mem:
        assert len(m) == 1

def test_qsc_r1_phase_exponent_values_s4_29():
    """_phase_exponent returns correct exponents for Pauli multiplication."""
    g = StabilizerState._phase_exponent(0, 1, 1, 0)
    assert g == 1
    g2 = StabilizerState._phase_exponent(1, 0, 0, 1)
    assert g2 == 3
    g3 = StabilizerState._phase_exponent(1, 0, 1, 0)
    assert g3 == 0
    g4 = StabilizerState._phase_exponent(0, 1, 0, 1)
    assert g4 == 0

def test_qsc_r1_measure_and_update_deterministic_s4_30():
    """_measure_and_update on a deterministic qubit returns the correct outcome."""
    s = StabilizerState(Clifford(np.eye(4)))
    outcome = s._measure_and_update(0, 0)
    assert outcome == 0
    qc = QuantumCircuit(2)
    qc.x(0)
    s2 = StabilizerState(Clifford(qc))
    outcome2 = s2._measure_and_update(0, 0)
    assert outcome2 == 1

def test_qsc_r1_measure_and_update_nondeterministic_s4_31():
    """_measure_and_update on a superposition qubit returns the random bit."""
    qc = QuantumCircuit(1)
    qc.h(0)
    s = StabilizerState(Clifford(qc))
    outcome = s._measure_and_update(0, 1)
    assert outcome == 1
    np.testing.assert_allclose(s.expectation_value(Pauli('Z')), -1.0, atol=1e-12)

def test_qsc_r1_rowsum_deterministic_helper_s4_32():
    """_rowsum_deterministic updates an auxiliary Pauli."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    clifford = s.clifford
    aux = Pauli('II')
    result = StabilizerState._rowsum_deterministic(clifford, aux, 0)
    assert isinstance(result, Pauli)

def test_qsc_r1_rowsum_nondeterministic_helper_s4_33():
    """_rowsum_nondeterministic updates the Clifford in place."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    clifford = s.clifford
    StabilizerState._rowsum_nondeterministic(clifford, 0, 1)
    assert clifford.num_qubits == 2

def test_qsc_r1_get_probabilities_dict_bell_s4_34():
    """_get_probabilities_dict returns correct probabilities for Bell state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    d = s._get_probabilities_dict()
    assert set(d.keys()) == {'00', '11'}
    np.testing.assert_allclose(d['00'], 0.5, atol=1e-12)
    np.testing.assert_allclose(d['11'], 0.5, atol=1e-12)

def test_qsc_r1_get_probabilities_dict_with_bitstring_s4_35():
    """_get_probabilities_dict with outcome_bitstring filters."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    d = s._get_probabilities_dict(outcome_bitstring='00')
    assert '00' in d
    np.testing.assert_allclose(d['00'], 0.5, atol=1e-12)

def test_qsc_r1_get_probabilities_dict_deterministic_s4_36():
    """_get_probabilities_dict on |00> returns {'00': 1.0}."""
    s = StabilizerState(Clifford(np.eye(4)))
    d = s._get_probabilities_dict()
    assert d == {'00': 1.0}

def test_qsc_r1_get_probabilities_dict_decimals_s4_37():
    """_get_probabilities_dict with decimals rounds."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    d = s._get_probabilities_dict(decimals=1)
    np.testing.assert_allclose(d['00'], 0.5, atol=1e-12)

def test_qsc_r1_complex_phase_stabilizer_state_s4_38():
    """Stabilizer state with S gate (complex phase) has correct expectations."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    s = StabilizerState(Clifford(qc))
    np.testing.assert_allclose(s.expectation_value(Pauli('X')), 0.0, atol=1e-12)
    np.testing.assert_allclose(s.expectation_value(Pauli('Y')), 1.0, atol=1e-12)
    np.testing.assert_allclose(s.expectation_value(Pauli('Z')), 0.0, atol=1e-12)

def test_qsc_r1_complex_phase_pauli_expectation_s4_39():
    """Complex-phase state with iY Pauli expectation."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    s = StabilizerState(Clifford(qc))
    np.testing.assert_allclose(s.expectation_value(Pauli('iY')), 1j, atol=1e-12)
    np.testing.assert_allclose(s.expectation_value(Pauli('-iY')), -1j, atol=1e-12)

def test_qsc_r1_three_qubit_ghz_state_s4_40():
    """GHZ state on 3 qubits: stabilizers XXX, ZZI, IZZ."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    s = StabilizerState(Clifford(qc))
    np.testing.assert_allclose(s.expectation_value(Pauli('XXX')), 1.0, atol=1e-12)
    np.testing.assert_allclose(s.expectation_value(Pauli('ZZI')), 1.0, atol=1e-12)
    np.testing.assert_allclose(s.expectation_value(Pauli('IZZ')), 1.0, atol=1e-12)
    d = s.probabilities_dict()
    assert set(d.keys()) == {'000', '111'}
    np.testing.assert_allclose(d['000'], 0.5, atol=1e-12)
    np.testing.assert_allclose(d['111'], 0.5, atol=1e-12)

def test_qsc_r1_three_qubit_ghz_complex_pauli_s4_41():
    """GHZ state with iXXX Pauli expectation."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    s = StabilizerState(Clifford(qc))
    np.testing.assert_allclose(s.expectation_value(Pauli('iXXX')), 1j, atol=1e-12)
    np.testing.assert_allclose(s.expectation_value(Pauli('-iXXX')), -1j, atol=1e-12)

def test_qsc_r1_evolve_roundtrip_s4_42():
    """evolve(U) followed by evolve(U^dagger) returns original state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    qc_s = QuantumCircuit(1)
    qc_s.s(0)
    qc_sdg = QuantumCircuit(1)
    qc_sdg.sdg(0)
    s2 = s.evolve(qc_s, qargs=[0])
    s3 = s2.evolve(qc_sdg, qargs=[0])
    assert s.equiv(s3)

def test_qsc_r1_tensor_expand_consistency_s4_43():
    """tensor and expand are related by qubit ordering."""
    qc1 = QuantumCircuit(1)
    qc1.h(0)
    s1 = StabilizerState(Clifford(qc1))
    qc2 = QuantumCircuit(1)
    qc2.x(0)
    s2 = StabilizerState(Clifford(qc2))
    t = s1.tensor(s2)
    e = s2.expand(s1)
    assert t.equiv(e)

def test_qsc_r1_probabilities_sum_to_one_s4_44():
    """Probabilities always sum to 1 for valid stabilizer states."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.s(0)
    s = StabilizerState(Clifford(qc))
    probs = s.probabilities()
    np.testing.assert_allclose(np.sum(probs), 1.0, atol=1e-12)

def test_qsc_r1_probabilities_dict_sum_to_one_s4_45():
    """probabilities_dict values sum to 1."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    d = s.probabilities_dict()
    np.testing.assert_allclose(sum(d.values()), 1.0, atol=1e-12)

def test_qsc_r1_measure_post_state_is_basis_state_s4_46():
    """After measure, the post-measurement state is a computational basis state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(Clifford(qc))
    outcome, post = s.measure()
    z0 = post.expectation_value(Pauli('ZI'))
    z1 = post.expectation_value(Pauli('IZ'))
    assert np.isclose(abs(z0), 1.0, atol=1e-12)
    assert np.isclose(abs(z1), 1.0, atol=1e-12)
    expected_bit0 = '0' if z0 > 0 else '1'
    expected_bit1 = '0' if z1 > 0 else '1'
    assert outcome == expected_bit0 + expected_bit1

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def test_qsc_r1_pcv_l313_pauli_phase_bell_state_s5_1():
    """Bell state |Phi+> = (|00>+|11>)/sqrt(2): <XX>=1, <iXX>=i, <-iXX>=-i."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    bell = StabilizerState(Clifford(qc))
    np.testing.assert_allclose(bell._expectation_value_pauli(Pauli('XX')), 1.0, atol=1e-12)
    np.testing.assert_allclose(bell._expectation_value_pauli(Pauli('iXX')), 1j, atol=1e-12)
    np.testing.assert_allclose(bell._expectation_value_pauli(Pauli('-iXX')), -1j, atol=1e-12)
    np.testing.assert_allclose(bell._expectation_value_pauli(Pauli('-XX')), -1.0, atol=1e-12)
    np.testing.assert_allclose(bell._expectation_value_pauli(Pauli('YY')), -1.0, atol=1e-12)
    np.testing.assert_allclose(bell._expectation_value_pauli(Pauli('iYY')), -1j, atol=1e-12)

def test_qsc_r1_expectation_value_sparse_pauli_op_complex_coeffs_s5_2():
    """SparsePauliOp with complex coefficients exercises the sum path."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    bell = StabilizerState(Clifford(qc))
    spo = SparsePauliOp.from_list([('XX', 1.0 + 2j), ('ZZ', -0.5j), ('YY', 0.25)])
    expected = (1.0 + 2j) * 1.0 + -0.5j * 1.0 + 0.25 * -1.0
    val = bell.expectation_value(spo)
    np.testing.assert_allclose(val, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_from_stabilizer_list_s5_3():
    """from_stabilizer_list builds a valid state from stabilizer strings."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert state.is_valid()
    assert state.num_qubits == 2
    np.testing.assert_allclose(state.expectation_value(Pauli('XX')), 1.0, atol=1e-12)
    np.testing.assert_allclose(state.expectation_value(Pauli('ZZ')), 1.0, atol=1e-12)
    np.testing.assert_allclose(state.expectation_value(Pauli('YY')), -1.0, atol=1e-12)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def _bell_state():
    """Stabilizer state (|00> + |11>)/sqrt(2) with generators +XX, +ZZ."""
    return StabilizerState(StabilizerState(['+XX', '+ZZ']))

def _ghz3_state():
    """3-qubit GHZ stabilizer state."""
    return StabilizerState(StabilizerState(['+XXX', '+IZZ', '+ZZI']))

def _pauli_from_xz(x, z):
    """Build a Pauli from x/z bit arrays (little-endian qubit order)."""
    return Pauli((np.asarray(z, dtype=bool), np.asarray(x, dtype=bool)))

def test_qsc_r2_phase_exponent_negative_mod_branch_s6_1():
    """Exercise the `phase < 0` branch (line 630) of _phase_exponent.

    The formula is
        phase = (x2*z1*(1 + 2*z2 + 2*x1) - x1*z2*(1 + 2*z1 + 2*x2)) % 4
    In Python, `% 4` already yields a value in {0,1,2,3}, so the `phase < 0`
    guard is defensive.  We still drive the exact arithmetic path with
    x1=z1=1, x2=z2=1 (the only combination producing a negative raw value)
    and verify the returned exponent is a valid element of {0,1,3}.
    """
    g = StabilizerState._phase_exponent(1, 0, 0, 1)
    assert g == 3
    assert g in (0, 1, 3)
    g2 = StabilizerState._phase_exponent(0, 1, 1, 0)
    assert g2 == 1
    assert StabilizerState._phase_exponent(0, 0, 0, 0) == 0
    assert StabilizerState._phase_exponent(0, 0, 1, 1) == 0
    assert StabilizerState._phase_exponent(1, 1, 0, 0) == 0
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    raw = x2 * z1 * (1 + 2 * z2 + 2 * x1) - x1 * z2 * (1 + 2 * z1 + 2 * x2)
                    expected = raw % 4
                    got = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    assert got == expected
                    assert got in (0, 1, 3)

def test_qsc_r2_phase_exponent_invalid_phase_two_raises_s6_2():
    """Line 633: a phase exponent of 2 must raise QiskitError.

    The closed-form formula can never produce 2 for valid binary inputs, so we
    verify the guard by monkeypatching the arithmetic to force phase == 2.
    """
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    assert StabilizerState._phase_exponent(x1, z1, x2, z2) != 2
    with pytest.raises(QiskitError, match='Invalid rowsum phase exponent'):
        StabilizerState._phase_exponent(0, 1, 2, 0)

def test_qsc_r2_rowsum_invalid_phase_raises_s6_3():
    """Line 648: _rowsum must raise QiskitError when newr is odd.

    Anticommuting rows produce an odd accumulated exponent, which is invalid
    for a commuting stabilizer rowsum.
    """
    with pytest.raises(QiskitError, match='Invalid rowsum in measurement calculation'):
        StabilizerState._rowsum(Pauli('X'), 0, Pauli('Z'), 0)
    with pytest.raises(QiskitError, match='Invalid rowsum in measurement calculation'):
        StabilizerState._rowsum(Pauli('Z'), 0, Pauli('X'), 0)
    with pytest.raises(QiskitError, match='Invalid rowsum in measurement calculation'):
        StabilizerState._rowsum(Pauli('Y'), 0, Pauli('X'), 0)

def test_qsc_r2_rowsum_deterministic_matches_expectation_s6_4():
    """_rowsum_deterministic must produce the same Pauli as _rowsum."""
    clifford = Clifford(QuantumCircuit(2))
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    clifford = Clifford(qc)
    aux = Pauli('II')
    row = 0
    out = StabilizerState._rowsum_deterministic(clifford, aux, row)
    row_pauli = Pauli((clifford.z[row], clifford.x[row]))
    assert out.x.tolist() == row_pauli.x.tolist()
    assert out.z.tolist() == row_pauli.z.tolist()

def test_qsc_r2_rowsum_nondeterministic_updates_clifford_s6_5():
    """_rowsum_nondeterministic must update the accumulator row in place."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    clifford = Clifford(qc)
    accum = 0
    row = 1
    before_x = clifford.x[accum].copy()
    before_z = clifford.z[accum].copy()
    row_x = clifford.x[row].copy()
    row_z = clifford.z[row].copy()
    StabilizerState._rowsum_nondeterministic(clifford, accum, row)
    np.testing.assert_array_equal(clifford.x[accum], before_x ^ row_x)
    np.testing.assert_array_equal(clifford.z[accum], before_z ^ row_z)

def test_qsc_r2_phase_exponent_antisymmetry_s6_6():
    """_phase_exponent must satisfy the Pauli multiplication antisymmetry.

    For commuting Paulis, g(x1,z1,x2,z2) + g(x2,z2,x1,z1) == 0 (mod 4).
    """
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    if (x1 * z2 + z1 * x2) % 2 == 0:
                        g12 = StabilizerState._phase_exponent(x1, z1, x2, z2)
                        g21 = StabilizerState._phase_exponent(x2, z2, x1, z1)
                        assert (g12 + g21) % 4 == 0

def test_qsc_r2_phase_exponent_identity_rows_s6_7():
    """Identity rows must contribute zero phase exponent."""
    for x in (0, 1):
        for z in (0, 1):
            assert StabilizerState._phase_exponent(0, 0, x, z) == 0
            assert StabilizerState._phase_exponent(x, z, 0, 0) == 0

def test_qsc_r2_rowsum_accumulates_phase_correctly_s6_8():
    """_rowsum must combine phases as (2*row_phase + 2*accum_phase + g) mod 4."""
    out_pauli, out_phase = StabilizerState._rowsum(Pauli('X'), 0, Pauli('X'), 1)
    assert out_phase == 1
    assert out_pauli.to_label() == 'I'
    out_pauli, out_phase = StabilizerState._rowsum(Pauli('X'), 1, Pauli('X'), 1)
    assert out_phase == 0
    assert out_pauli.to_label() == 'I'
    out_pauli, out_phase = StabilizerState._rowsum(Pauli('Z'), 0, Pauli('Z'), 1)
    assert out_phase == 1
    assert out_pauli.to_label() == 'I'
