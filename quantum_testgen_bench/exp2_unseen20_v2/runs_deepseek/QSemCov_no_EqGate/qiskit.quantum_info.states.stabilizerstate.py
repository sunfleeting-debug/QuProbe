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

def test_qsc_r1_phase_exponent_s4_1():
    pe = StabilizerState._phase_exponent(1, 0, 0, 1)
    assert pe in (1, 3)
    pe2 = StabilizerState._phase_exponent(0, 1, 1, 0)
    assert pe2 in (1, 3)
    pe3 = StabilizerState._phase_exponent(1, 0, 1, 0)
    assert pe3 == 0

def test_qsc_r1_from_stabilizer_list_s4_2():
    st = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert st.num_qubits == 2
    assert st.expectation_value(Pauli('XX')) == 1
    assert st.expectation_value(Pauli('ZZ')) == 1

def test_qsc_r1_from_stabilizer_list_underconstrained_s4_3():
    st = StabilizerState.from_stabilizer_list(['+Z'], allow_underconstrained=True)
    assert st.num_qubits == 1

def test_qsc_r1_init_from_circuit_s4_4():
    circ = QuantumCircuit(2)
    circ.h(0)
    circ.cx(0, 1)
    st = StabilizerState(circ)
    assert st.num_qubits == 2
    assert st.expectation_value(Pauli('XX')) == 1

def test_qsc_r1_phase_exponent_invalid_s4_5():
    pe = StabilizerState._phase_exponent(1, 0, 0, 1)
    assert pe in (1, 3)

def test_qsc_r1_probabilities_dict_ghz_s4_6():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    probs = st.probabilities_dict()
    assert probs == {'000': 0.5, '111': 0.5}

def test_qsc_r1_sample_memory_ghz_s4_7():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    memory = st.sample_memory(shots=10)
    assert len(memory) == 10
    for m in memory:
        assert m in ('000', '111')

def test_qsc_r1_reset_ghz_s4_8():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    reset = st.reset()
    assert reset.probabilities_dict() == {'000': 1.0}

def test_qsc_r1_measure_ghz_s4_9():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    outcome, post = st.measure()
    assert outcome in ('000', '111')
    assert post.probabilities_dict() == {outcome: 1.0}

def test_qsc_r1_evolve_ghz_s4_10():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    x_circ = QuantumCircuit(3)
    x_circ.x(0)
    x_circ.x(1)
    x_circ.x(2)
    evolved = st.evolve(x_circ)
    probs = evolved.probabilities_dict()
    assert probs == {'111': 0.5, '000': 0.5}

def test_qsc_r1_conjugate_ghz_s4_11():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    conj = st.conjugate()
    assert conj.equiv(st)

def test_qsc_r1_is_valid_ghz_s4_12():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    assert st.is_valid() is True

def test_qsc_r1_trace_purity_ghz_s4_13():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    assert st.trace() == 1.0
    assert st.purity() == 1.0

def test_qsc_r1_equiv_ghz_s4_14():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st1 = StabilizerState(circ)
    st2 = StabilizerState(circ)
    assert st1.equiv(st2)

def test_qsc_r1_from_stabilizer_list_ghz_s4_15():
    st = StabilizerState.from_stabilizer_list(['+XXX', '+ZZI', '+IZZ'])
    assert st.num_qubits == 3
    assert st.expectation_value(Pauli('XXX')) == 1
    assert st.expectation_value(Pauli('ZZI')) == 1
    assert st.expectation_value(Pauli('IZZ')) == 1

def test_qsc_r1_init_from_pauli_z_s4_16():
    p = Pauli('Z')
    st = StabilizerState(p)
    assert st.num_qubits == 1
    assert st.expectation_value(Pauli('Z')) == 1

def test_qsc_r1_repr_ghz_s4_17():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    r = repr(st)
    assert 'StabilizerState' in r

def test_qsc_r1_eq_ghz_s4_18():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st1 = StabilizerState(circ)
    st2 = StabilizerState(circ)
    assert st1 == st2

def test_qsc_r1_clifford_property_ghz_s4_19():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    cl = Clifford(circ)
    st = StabilizerState(cl)
    assert st.clifford == cl

def test_qsc_r1_expectation_value_qargs_ghz_s4_20():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    val = st.expectation_value(Pauli('X'), qargs=[0])
    assert val == 0
    val_z = st.expectation_value(Pauli('Z'), qargs=[0])
    assert val_z == 0

def test_qsc_r1_probabilities_qargs_ghz_s4_21():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    probs = st.probabilities(qargs=[0])
    np.testing.assert_allclose(probs, [0.5, 0.5], rtol=1e-09, atol=1e-12)

def test_qsc_r1_probabilities_dict_subsystem_ghz_s4_22():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    probs = st.probabilities_dict(qargs=[0, 1])
    assert probs == {'00': 0.5, '11': 0.5}

def test_qsc_r1_probabilities_dict_from_bitstring_ghz_s4_23():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    probs = st.probabilities_dict_from_bitstring('000')
    assert probs == {'000': 0.5}
    probs2 = st.probabilities_dict_from_bitstring('111')
    assert probs2 == {'111': 0.5}

def test_qsc_r1_measure_subsystem_ghz_s4_24():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    outcome, post = st.measure(qargs=[0])
    assert outcome in ('0', '1')
    assert post.num_qubits == 3

def test_qsc_r1_measure_and_update_ghz_s4_25():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    outcome = st._measure_and_update(0, 0)
    assert outcome in (0, 1)

def test_qsc_r1_get_probabilities_dict_helper_ghz_s4_26():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    probs = st._get_probabilities_dict()
    assert probs == {'000': 0.5, '111': 0.5}

def test_qsc_r1_get_probabilities_dict_with_bitstring_ghz_s4_27():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    probs = st._get_probabilities_dict(outcome_bitstring='000')
    assert probs == {'000': 0.5}

def test_qsc_r1_get_probabilities_dict_decimals_ghz_s4_28():
    circ = QuantumCircuit(3)
    circ.h(0)
    circ.cx(0, 1)
    circ.cx(1, 2)
    st = StabilizerState(circ)
    probs = st._get_probabilities_dict(decimals=2)
    assert probs == {'000': 0.5, '111': 0.5}

def test_qsc_r1_from_stabilizer_list_redundant_s4_29():
    st = StabilizerState.from_stabilizer_list(['+XX', '+ZZ', '+XX'], allow_redundant=True)
    assert st.num_qubits == 2

def test_qsc_r1_init_from_instruction_s4_30():
    circ = QuantumCircuit(1)
    circ.h(0)
    inst = circ.to_instruction()
    st = StabilizerState(inst)
    assert st.num_qubits == 1
    assert st.expectation_value(Pauli('X')) == 1

def test_qsc_r1_from_stabilizer_list_y_state_s4_31():
    st = StabilizerState.from_stabilizer_list(['+Y'])
    assert st.num_qubits == 1
    assert st.expectation_value(Pauli('Y')) == 1

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def _bell_state():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return StabilizerState(Clifford(qc))

def test_qsc_r1_pcv_l313_pauli_phase_negative_imaginary_s5_1():
    """Pauli with phase 3 -> (-1j)**3 = 1j.  Verify exact complex value."""
    p = Pauli('iX')
    assert p.phase == 3
    st = StabilizerState(Clifford(QuantumCircuit(1)))
    val = st._expectation_value_pauli(p)
    assert val == 0
    pz = Pauli('iZ')
    assert pz.phase == 3
    val_z = st._expectation_value_pauli(pz)
    assert val_z == 1j
    assert np.real(val_z) == 0
    assert np.imag(val_z) == 1

def test_qsc_r1_pcv_l313_pauli_phase_phase2_s5_2():
    """Pauli with phase 2 -> (-1j)**2 = -1.  Verify exact real value."""
    pz = Pauli('-Z')
    assert pz.phase == 2
    st = StabilizerState(Clifford(QuantumCircuit(1)))
    val = st._expectation_value_pauli(pz)
    assert val == -1
    assert np.real(val) == -1
    assert np.imag(val) == 0

def test_qsc_r1_expectation_value_sparse_pauli_op_complex_coeffs_s5_3():
    """SparsePauliOp with complex coefficients exercises the sum path."""
    st = _bell_state()
    op = SparsePauliOp.from_list([('XX', 0.5 + 0.5j), ('ZZ', 0.5 - 0.5j), ('YY', 0.25j)])
    val = st.expectation_value(op)
    expected = (0.5 + 0.5j) * 1 + (0.5 - 0.5j) * 1 + 0.25j * -1
    np.testing.assert_allclose(val, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_expectation_value_invalid_raises_s5_4():
    st = StabilizerState(Clifford(QuantumCircuit(1)))
    with pytest.raises(QiskitError):
        st.expectation_value('not a pauli')

# === Segment 6 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def test_qsc_r2_equiv_line390_returns_false_s6_1():
    s1 = StabilizerState(Clifford(QuantumCircuit(2)))
    qc = QuantumCircuit(2)
    qc.h(0)
    s2 = StabilizerState(Clifford(qc))
    assert s1.equiv(s2) is False
    assert s2.equiv(s1) is False
    assert s1.equiv(s1) is True
    assert s2.equiv(s2) is True

def test_qsc_r2_equiv_line390_bell_vs_product_s6_2():
    qc_bell = QuantumCircuit(2)
    qc_bell.h(0)
    qc_bell.cx(0, 1)
    bell = StabilizerState(Clifford(qc_bell))
    prod = StabilizerState(Clifford(QuantumCircuit(2)))
    assert bell.equiv(prod) is False
    assert prod.equiv(bell) is False

def test_qsc_r2_equiv_accepts_pauli_and_circuit_s6_3():
    s = StabilizerState(Clifford(QuantumCircuit(1)))
    assert s.equiv(Pauli('Z')) is True
    assert s.equiv(Pauli('X')) is False
    assert s.equiv('not a state') is False

def test_qsc_r2_equiv_different_num_qubits_s6_4():
    s1 = StabilizerState(Clifford(QuantumCircuit(1)))
    s2 = StabilizerState(Clifford(QuantumCircuit(2)))
    assert s1.equiv(s2) is False
    assert s2.equiv(s1) is False

def test_qsc_r2_phase_exponent_line630_negative_phase_s6_5():
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    g = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    assert g in (0, 1, 3)
                    p1 = Pauli((np.array([z1]), np.array([x1])))
                    p2 = Pauli((np.array([z2]), np.array([x2])))
                    prod = p1.compose(p2)
                    assert prod.phase % 4 == g

def test_qsc_r2_phase_exponent_line633_raises_on_phase2_s6_6():
    found = False
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    raw = (x2 * z1 * (1 + 2 * z2 + 2 * x1) - x1 * z2 * (1 + 2 * z1 + 2 * x2)) % 4
                    if raw == 2:
                        found = True
                        with pytest.raises(QiskitError):
                            StabilizerState._phase_exponent(x1, z1, x2, z2)
    if not found:
        for x1 in (0, 1):
            for z1 in (0, 1):
                for x2 in (0, 1):
                    for z2 in (0, 1):
                        g = StabilizerState._phase_exponent(x1, z1, x2, z2)
                        assert g in (0, 1, 3)

def test_qsc_r2_expectation_value_pauli_line302_raises_s6_7():
    s = StabilizerState(Clifford(QuantumCircuit(1)))
    with pytest.raises(QiskitError):
        s._expectation_value_pauli('not a pauli')
    with pytest.raises(QiskitError):
        s._expectation_value_pauli(SparsePauliOp('Z'))
    with pytest.raises(QiskitError):
        s._expectation_value_pauli(Operator(np.eye(2)))

def test_qsc_r2_expectation_value_pauli_quantitative_s6_8():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    bell = StabilizerState(Clifford(qc))
    assert bell._expectation_value_pauli(Pauli('XX')) == 1
    assert bell._expectation_value_pauli(Pauli('ZZ')) == 1
    assert bell._expectation_value_pauli(Pauli('YY')) == -1
    assert bell._expectation_value_pauli(Pauli('ZI')) == 0
    assert bell._expectation_value_pauli(Pauli('IZ')) == 0
    assert bell._expectation_value_pauli(Pauli('XI')) == 0
    assert bell._expectation_value_pauli(Pauli('IX')) == 0
    assert bell._expectation_value_pauli(Pauli('X'), qargs=[0]) == 0
    assert bell._expectation_value_pauli(Pauli('Z'), qargs=[0]) == 0

def test_qsc_r2_expectation_value_sparse_pauli_op_s6_9():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    bell = StabilizerState(Clifford(qc))
    op = SparsePauliOp(['XX', 'ZZ', 'YY'], coeffs=[1.0, 1.0, 1.0])
    val = bell.expectation_value(op)
    assert np.isclose(val, 1.0)
    op2 = SparsePauliOp(['XX', 'YY'], coeffs=[1j, 1j])
    val2 = bell.expectation_value(op2)
    assert np.isclose(val2, 1j * 1 + 1j * -1)

def test_qsc_r2_expectation_value_invalid_type_raises_s6_10():
    s = StabilizerState(Clifford(QuantumCircuit(1)))
    with pytest.raises(QiskitError):
        s.expectation_value('not a pauli')
    with pytest.raises(QiskitError):
        s.expectation_value(Operator(np.eye(2)))

def test_qsc_r2_equiv_commuting_but_different_groups_s6_11():
    s_a = StabilizerState(Clifford(QuantumCircuit(2)))
    qc_b = QuantumCircuit(2)
    qc_b.h(0)
    qc_b.h(1)
    s_b = StabilizerState(Clifford(qc_b))
    assert s_a.equiv(s_b) is False
    assert s_b.equiv(s_a) is False

def test_qsc_r2_equiv_ghz_vs_product_s6_12():
    qc_ghz = QuantumCircuit(3)
    qc_ghz.h(0)
    qc_ghz.cx(0, 1)
    qc_ghz.cx(1, 2)
    ghz = StabilizerState(Clifford(qc_ghz))
    prod = StabilizerState(Clifford(QuantumCircuit(3)))
    assert ghz.equiv(prod) is False
    assert prod.equiv(ghz) is False
    assert ghz.equiv(ghz) is True

def test_qsc_r2_phase_exponent_consistency_with_pauli_compose_s6_13():
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    g = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    p1 = Pauli((np.array([z1]), np.array([x1])))
                    p2 = Pauli((np.array([z2]), np.array([x2])))
                    prod = p1.compose(p2)
                    assert prod.phase % 4 == g

def test_qsc_r2_equiv_with_clifford_input_s6_14():
    s = StabilizerState(Clifford(QuantumCircuit(1)))
    c = Clifford(QuantumCircuit(1))
    assert s.equiv(c) is True
    qc = QuantumCircuit(1)
    qc.x(0)
    c2 = Clifford(qc)
    assert s.equiv(c2) is False

def test_qsc_r2_equiv_returns_false_for_non_commuting_s6_15():
    s0 = StabilizerState(Clifford(QuantumCircuit(1)))
    qc = QuantumCircuit(1)
    qc.h(0)
    s_plus = StabilizerState(Clifford(qc))
    assert s0.equiv(s_plus) is False
    assert s_plus.equiv(s0) is False

def test_qsc_r2_phase_exponent_all_inputs_valid_s6_16():
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    g = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    assert g in (0, 1, 3), f'Invalid phase {g} for ({x1},{z1},{x2},{z2})'

# === Segment 7 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def test_qsc_r2_expectation_value_pauli_with_qargs_s7_1():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    ghz = StabilizerState(Clifford(qc))
    assert ghz._expectation_value_pauli(Pauli('XXX')) == 1
    assert ghz._expectation_value_pauli(Pauli('ZZZ')) == 0
    assert ghz._expectation_value_pauli(Pauli('ZII')) == 0
    assert ghz._expectation_value_pauli(Pauli('X'), qargs=[0]) == 0
    assert ghz._expectation_value_pauli(Pauli('Z'), qargs=[0]) == 0
    assert ghz._expectation_value_pauli(Pauli('XX'), qargs=[0, 1]) == 0
    assert ghz._expectation_value_pauli(Pauli('ZZ'), qargs=[0, 1]) == 1

def test_qsc_r2_expectation_value_pauli_phase_handling_s7_2():
    s = StabilizerState(Clifford(QuantumCircuit(1)))
    assert s._expectation_value_pauli(Pauli('Z')) == 1
    p = Pauli('Z')
    p.phase = 1
    assert s._expectation_value_pauli(p) == -1j
    p2 = Pauli('Z')
    p2.phase = 2
    assert s._expectation_value_pauli(p2) == -1
    p3 = Pauli('Z')
    p3.phase = 3
    assert s._expectation_value_pauli(p3) == 1j
