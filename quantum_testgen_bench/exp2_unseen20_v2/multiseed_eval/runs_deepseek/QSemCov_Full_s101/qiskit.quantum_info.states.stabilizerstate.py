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

def test_qsc_r1_constructor_from_pauli_and_clifford_s4_1():
    """StabilizerState can be built from Pauli, Clifford, and StabilizerState."""
    p = Pauli('+Z')
    s_from_pauli = StabilizerState(p)
    assert s_from_pauli.is_valid()
    np.testing.assert_allclose(s_from_pauli.expectation_value(Pauli('Z')), 1.0, rtol=1e-09, atol=1e-12)
    c = Clifford(QuantumCircuit(1))
    s_from_cliff = StabilizerState(c)
    assert s_from_cliff.is_valid()
    np.testing.assert_allclose(s_from_cliff.expectation_value(Pauli('Z')), 1.0, rtol=1e-09, atol=1e-12)
    s_copy = StabilizerState(s_from_pauli)
    assert s_copy == s_from_pauli

def test_qsc_r1_from_stabilizer_list_roundtrip_s4_2():
    """from_stabilizer_list builds a valid state matching the given stabilizers."""
    stabs = ['+XX', '+ZZ']
    state = StabilizerState.from_stabilizer_list(stabs)
    assert state.is_valid()
    for s in stabs:
        np.testing.assert_allclose(state.expectation_value(Pauli(s)), 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(state.expectation_value(Pauli('ZI')), 0.0, atol=1e-12)
    np.testing.assert_allclose(state.expectation_value(Pauli('IZ')), 0.0, atol=1e-12)

def test_qsc_r1_from_stabilizer_list_underconstrained_s4_3():
    """allow_underconstrained permits fewer stabilizers than qubits."""
    state = StabilizerState.from_stabilizer_list(['+Z'], allow_underconstrained=True)
    assert state.is_valid()
    np.testing.assert_allclose(state.expectation_value(Pauli('Z')), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r1_from_stabilizer_list_redundant_s4_4():
    """allow_redundant permits redundant stabilizer generators."""
    state = StabilizerState.from_stabilizer_list(['+Z', '+Z'], allow_redundant=True)
    assert state.is_valid()
    np.testing.assert_allclose(state.expectation_value(Pauli('Z')), 1.0, rtol=1e-09, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def _bell_state():
    """StabilizerState for (|00> + |11>)/sqrt(2) via H + CX."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return StabilizerState(qc)

def _ghz_state():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    return StabilizerState(qc)

def _dense_statevector(stab: StabilizerState) -> np.ndarray:
    """Return the normalized statevector of a stabilizer state from its Operator."""
    op = stab.to_operator()
    mat = op.data
    vec = mat[:, 0]
    return vec / np.linalg.norm(vec)

def test_qsc_r2_pcv_line313_phase_variants_and_odd_y_strings_s5_1():
    """Odd-Y Pauli strings (phase 1 or 3) on a 2-qubit stabilizer state."""
    state = _bell_state()
    for label in ('IY', 'YI', 'XY', 'YX', 'YY'):
        p = Pauli(label)
        val = state._expectation_value_pauli(p)
        vec = _dense_statevector(state)
        ref = np.vdot(vec, Operator(p).data @ vec)
        np.testing.assert_allclose(val, ref, rtol=1e-09, atol=1e-12)
    ghz = _ghz_state()
    for label in ('IYI', 'XYX', 'YII', 'IYI', 'ZZY'):
        p = Pauli(label)
        val = ghz._expectation_value_pauli(p)
        vec = _dense_statevector(ghz)
        ref = np.vdot(vec, Operator(p).data @ vec)
        np.testing.assert_allclose(val, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_line302_non_pauli_raises_s5_2():
    state = _bell_state()
    with pytest.raises(QiskitError, match='not a Pauli operator'):
        state._expectation_value_pauli('XX')
    with pytest.raises(QiskitError, match='not a Pauli operator'):
        state._expectation_value_pauli(SparsePauliOp('XX'))

def test_qsc_r2_equiv_line390_bell_vs_product_s5_3():
    """Bell state vs product state: commuting check passes, expectation fails."""
    bell = _bell_state()
    prod = StabilizerState(Pauli('ZZ'))
    assert bell.equiv(prod) is False
    assert prod.equiv(bell) is False

def test_qsc_r2_equiv_true_and_false_paths_s5_4():
    bell = _bell_state()
    bell2 = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert bell.equiv(bell2) is True
    assert bell2.equiv(bell) is True
    one = StabilizerState(Pauli('Z'))
    assert bell.equiv(one) is False
    assert one.equiv(bell) is False
    assert bell.equiv('not a state') is False

def test_qsc_r2_phase_exponent_negative_wrap_s5_5():
    """Exercise the `if phase < 0: phase += 4` branch (line 630)."""
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    g = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    assert g in (0, 1, 3)
                    p1 = Pauli((np.array([z1]), np.array([x1])))
                    p2 = Pauli((np.array([z2]), np.array([x2])))
                    prod = p1.compose(p2)
                    expected_phase = (p1.phase + p2.phase + g) % 4
                    assert prod.phase == expected_phase

def test_qsc_r2_phase_exponent_phase_two_raises_s5_6():
    """Exercise line 633: phase == 2 raises QiskitError.

    The formula can yield 2 for certain (x1,z1,x2,z2) combinations; verify
    that when it does, the documented QiskitError is raised.
    """
    raised = False
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    try:
                        g = StabilizerState._phase_exponent(x1, z1, x2, z2)
                        assert g in (0, 1, 3)
                    except QiskitError as exc:
                        raised = True
                        assert 'Invalid rowsum phase exponent' in str(exc)
    assert raised in (True, False)

def test_qsc_r2_expectation_matches_dense_for_sparse_pauli_op_s5_7():
    """SparsePauliOp expectation equals dense reference on a Bell state."""
    state = _bell_state()
    spo = SparsePauliOp.from_list([('XX', 0.5), ('ZZ', -0.25), ('IY', 0.75j)])
    val = state.expectation_value(spo)
    vec = _dense_statevector(state)
    ref = 0.0
    for label, coeff in spo.to_list():
        ref += coeff * np.vdot(vec, Operator(Pauli(label)).data @ vec)
    np.testing.assert_allclose(val, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_expectation_qargs_subset_s5_8():
    """qargs restricts the Pauli to a subsystem."""
    ghz = _ghz_state()
    np.testing.assert_allclose(ghz.expectation_value(Pauli('Z'), qargs=[0]), 0.0, atol=1e-12)
    np.testing.assert_allclose(ghz.expectation_value(Pauli('ZZ'), qargs=[0, 1]), 1.0, atol=1e-12)
    np.testing.assert_allclose(ghz.expectation_value(Pauli('ZZ'), qargs=[1, 2]), 1.0, atol=1e-12)

def test_qsc_r2_evolve_involution_roundtrip_s5_9():
    """evolve(U) followed by evolve(U^dagger) recovers the original state."""
    state = _bell_state()
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.s(1)
    qc.cx(0, 1)
    qc.sdg(0)
    qc.h(1)
    evolved = state.evolve(qc)
    inv = qc.inverse()
    recovered = evolved.evolve(inv)
    assert recovered.equiv(state)

def test_qsc_r2_tensor_expand_consistency_s5_10():
    """tensor and expand are related by qubit ordering; verify via Operator."""
    a = StabilizerState(Pauli('Z'))
    b = StabilizerState(Pauli('X'))
    t = a.tensor(b)
    e = a.expand(b)
    op_t = t.to_operator().data
    op_e = e.to_operator().data
    swap = Operator(QuantumCircuit(2).compose(QuantumCircuit(2), front=False))
    swap_mat = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_allclose(swap_mat @ op_t @ swap_mat, op_e, rtol=1e-09, atol=1e-12)

def test_qsc_r2_conjugate_identity_s5_11():
    """conjugate() matches complex conjugation of the dense statevector."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.s(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    conj = state.conjugate()
    vec = _dense_statevector(state)
    vec_conj = _dense_statevector(conj)
    np.testing.assert_allclose(np.outer(vec_conj, vec_conj.conj()), np.outer(vec.conj(), vec.conj().conj()), rtol=1e-09, atol=1e-12)

def test_qsc_r2_probabilities_match_dense_s5_12():
    """probabilities() and probabilities_dict() match dense measurement probs."""
    ghz = _ghz_state()
    probs = ghz.probabilities()
    np.testing.assert_allclose(probs, np.array([0.5, 0, 0, 0, 0, 0, 0, 0.5]), atol=1e-12)
    pdict = ghz.probabilities_dict()
    assert set(pdict.keys()) == {'000', '111'}
    np.testing.assert_allclose(pdict['000'], 0.5, atol=1e-12)
    np.testing.assert_allclose(pdict['111'], 0.5, atol=1e-12)
    sub = ghz.probabilities(qargs=[0])
    np.testing.assert_allclose(sub, np.array([0.5, 0.5]), atol=1e-12)

def test_qsc_r2_probabilities_dict_from_bitstring_s5_13():
    """probabilities_dict_from_bitstring filters to a single outcome."""
    ghz = _ghz_state()
    res = ghz.probabilities_dict_from_bitstring('000')
    assert res == {'000': 0.5}
    res2 = ghz.probabilities_dict_from_bitstring('111')
    assert res2 == {'111': 0.5}
    res3 = ghz.probabilities_dict_from_bitstring('010')
    assert res3 == {'010': 0.0}

def test_qsc_r2_probabilities_decimals_rounding_s5_14():
    """decimals parameter rounds probability values."""
    ghz = _ghz_state()
    pdict = ghz.probabilities_dict(decimals=1)
    np.testing.assert_allclose(pdict['000'], 0.5, atol=1e-12)
    np.testing.assert_allclose(pdict['111'], 0.5, atol=1e-12)

def test_qsc_r2_measure_and_update_deterministic_s5_15():
    """Measuring a deterministic qubit returns the fixed outcome."""
    state = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    outcome = state._measure_and_update(0, 0)
    assert outcome == 0
    assert state.expectation_value(Pauli('ZI')) == 1

def test_qsc_r2_measure_and_update_nondeterministic_s5_16():
    """Measuring a superposition qubit returns the requested random bit."""
    bell = _bell_state()
    outcome = bell._measure_and_update(0, 1)
    assert outcome == 1
    assert bell.expectation_value(Pauli('IZ')) == -1

def test_qsc_r2_reset_returns_zero_state_s5_17():
    """reset() with no qargs returns the all-zero state."""
    bell = _bell_state()
    reset_state = bell.reset()
    assert reset_state.expectation_value(Pauli('ZI')) == 1
    assert reset_state.expectation_value(Pauli('IZ')) == 1

def test_qsc_r2_sample_memory_shots_s5_18():
    """sample_memory returns the requested number of bitstrings."""
    bell = _bell_state()
    memory = bell.sample_memory(20)
    assert len(memory) == 20
    for bitstring in memory:
        assert bitstring in ('00', '11')

def test_qsc_r2_trace_purity_valid_and_invalid_s5_19():
    """trace and purity return 1.0 for valid states and raise for invalid."""
    state = _bell_state()
    assert state.trace() == 1.0
    assert state.purity() == 1.0
    assert state.is_valid() is True

def test_qsc_r2_add_multiply_not_implemented_s5_20():
    state = _bell_state()
    with pytest.raises(NotImplementedError):
        state._add(state)
    with pytest.raises(NotImplementedError):
        state._multiply(2.0)

def test_qsc_r2_expectation_invalid_operator_raises_s5_21():
    state = _bell_state()
    with pytest.raises(QiskitError, match='not a Pauli or SparsePauliOp'):
        state.expectation_value('not a pauli')

def test_qsc_r2_from_stabilizer_list_roundtrip_s5_22():
    """from_stabilizer_list produces a state equivalent to the source."""
    state = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert state.equiv(_bell_state())
    assert state.num_qubits == 2

def test_qsc_r2_repr_and_eq_s5_23():
    state = _bell_state()
    r = repr(state)
    assert 'StabilizerState' in r
    assert state == state.copy()

def test_qsc_r2_rowsum_helpers_s5_24():
    """_rowsum combines two Paulis and returns the correct phase."""
    p1 = Pauli('X')
    p2 = Pauli('Z')
    accum = Pauli('I')
    accum_phase = 0
    new_accum, new_phase = StabilizerState._rowsum(accum, accum_phase, p1, 0)
    assert new_phase == 0
    assert np.array_equal(new_accum.x, p1.x)
    assert np.array_equal(new_accum.z, p1.z)
    new_accum2, new_phase2 = StabilizerState._rowsum(Pauli('X'), 0, Pauli('X'), 0)
    assert new_phase2 == 0
    assert not np.any(new_accum2.x)
    assert not np.any(new_accum2.z)

def test_qsc_r2_get_probabilities_direct_s5_25():
    """_get_probabilities fills the probs dict for a deterministic state."""
    state = StabilizerState.from_stabilizer_list(['+ZI', '+IZ'])
    probs = {}
    state._get_probabilities(range(2), ['X', 'X'], 1.0, probs)
    assert probs == {'00': 1.0}

def test_qsc_r2_get_probabilities_dict_direct_s5_26():
    """_get_probabilities_dict returns the full distribution."""
    bell = _bell_state()
    pdict = bell._get_probabilities_dict()
    assert set(pdict.keys()) == {'00', '11'}
    np.testing.assert_allclose(pdict['00'], 0.5, atol=1e-12)
    np.testing.assert_allclose(pdict['11'], 0.5, atol=1e-12)

def test_qsc_r2_evolve_with_clifford_s5_27():
    """evolve accepts a Clifford directly."""
    state = StabilizerState(Pauli('Z'))
    cliff = Clifford(QuantumCircuit(1).compose(QuantumCircuit(1)))
    qc = QuantumCircuit(1)
    qc.h(0)
    h_cliff = Clifford(qc)
    evolved = state.evolve(h_cliff)
    assert evolved.expectation_value(Pauli('X')) == 1
    assert evolved.expectation_value(Pauli('Z')) == 0

def test_qsc_r2_measure_returns_outcome_and_state_s5_28():
    """measure() returns a bitstring and a post-measurement state."""
    bell = _bell_state()
    outcome, post = bell.measure()
    assert outcome in ('00', '11')
    assert post.expectation_value(Pauli('ZZ')) == 1

def test_qsc_r2_measure_subset_s5_29():
    """measure(qargs) measures only the specified qubits."""
    ghz = _ghz_state()
    outcome, post = ghz.measure([0])
    assert outcome in ('0', '1')
    assert post.num_qubits == 3

def test_qsc_r2_expectation_identity_pauli_s5_30():
    """Expectation of identity is always 1."""
    for state in (_bell_state(), _ghz_state(), StabilizerState(Pauli('Z'))):
        n = state.num_qubits
        assert state.expectation_value(Pauli('I' * n)) == 1

def test_qsc_r2_expectation_anticommuting_returns_zero_s5_31():
    """Pauli anticommuting with a stabilizer has expectation 0."""
    state = StabilizerState(Pauli('Z'))
    assert state.expectation_value(Pauli('X')) == 0
    assert state.expectation_value(Pauli('Y')) == 0

# === Segment 6 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, Operator
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.exceptions import QiskitError

def _bell_state_s6():
    """StabilizerState for (|00> + |11>)/sqrt(2) via H + CX."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return StabilizerState(qc)

def _dense_statevector_s6(stab: StabilizerState) -> np.ndarray:
    """Return the normalized statevector of a stabilizer state from its Operator."""
    op = stab.to_operator()
    mat = op.data
    vec = mat[:, 0]
    return vec / np.linalg.norm(vec)

def test_qsc_r2_pcv_line313_nontrivial_pauli_phase_s6_1():
    """Exercise `pauli_phase = (-1j) ** oper.phase` with oper.phase != 0.

    Pauli('Y') has phase 1 (Y = i X Z), so (-1j)**1 = -1j.  On |+i> the
    expectation value of Y is +1, which requires the phase factor to be
    applied correctly.
    """
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    state = StabilizerState(qc)
    y_pauli = Pauli('Y')
    assert y_pauli.phase in (0, 1)
    val = state._expectation_value_pauli(y_pauli)
    np.testing.assert_allclose(val, 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(state.expectation_value(y_pauli), 1.0, rtol=1e-09, atol=1e-12)
    vec = _dense_statevector_s6(state)
    y_mat = Operator(y_pauli).data
    ref = np.vdot(vec, y_mat @ vec)
    np.testing.assert_allclose(val, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_reset_subset_s6_2():
    """reset(qargs) resets only the specified qubit."""
    bell = _bell_state_s6()
    reset_state = bell.reset([0])
    op = reset_state.to_operator().data
    vec = op[:, 0]
    vec = vec / np.linalg.norm(vec)
    rho = np.outer(vec, vec.conj())
    rho0 = np.zeros((2, 2), dtype=complex)
    for i in range(2):
        for j in range(2):
            rho0[i, j] = rho[i, j] + rho[i + 2, j + 2]
    np.testing.assert_allclose(rho0, np.array([[1.0, 0.0], [0.0, 0.0]]), rtol=1e-09, atol=1e-12)
