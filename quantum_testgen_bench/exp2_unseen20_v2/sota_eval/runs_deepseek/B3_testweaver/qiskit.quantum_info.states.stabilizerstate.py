# === Segment 0 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford
from qiskit.quantum_info.operators.symplectic.clifford_circuits import _append_x

def _make_state(num_qubits=2, seed=1234):
    """Helper: build a StabilizerState with a deterministic RNG seed."""
    state = StabilizerState(Clifford(np.eye(2 * num_qubits)))
    state.seed(seed)
    return state

def test_reset_all_returns_ground_state_s0_1():
    """reset(None) should return the all-zero ground state."""
    state = _make_state(3)
    _append_x(state.clifford, 0)
    _append_x(state.clifford, 2)
    reset_state = state.reset()
    assert isinstance(reset_state, StabilizerState)
    assert reset_state.clifford.num_qubits == 3
    assert np.array_equal(reset_state.clifford.tableau, Clifford(np.eye(6)).tableau)

def test_reset_all_does_not_mutate_original_s0_2():
    """reset(None) should not modify the original state."""
    state = _make_state(2)
    _append_x(state.clifford, 0)
    original_tableau = state.clifford.tableau.copy()
    _ = state.reset()
    assert np.array_equal(state.clifford.tableau, original_tableau)

def test_reset_single_qubit_returns_stabilizer_state_s0_3():
    """reset on a subset of qubits returns a StabilizerState of same size."""
    state = _make_state(3)
    _append_x(state.clifford, 1)
    reset_state = state.reset([1])
    assert isinstance(reset_state, StabilizerState)
    assert reset_state.clifford.num_qubits == 3

def test_reset_single_qubit_does_not_mutate_original_s0_4():
    """reset on a subset should not modify the original state."""
    state = _make_state(3)
    _append_x(state.clifford, 0)
    _append_x(state.clifford, 2)
    original_tableau = state.clifford.tableau.copy()
    _ = state.reset([1])
    assert np.array_equal(state.clifford.tableau, original_tableau)

def test_reset_subset_is_deterministic_with_seed_s0_5():
    """With the same seed, reset on a subset should be reproducible."""
    state_a = _make_state(3, seed=42)
    _append_x(state_a.clifford, 0)
    _append_x(state_a.clifford, 1)
    state_b = _make_state(3, seed=42)
    _append_x(state_b.clifford, 0)
    _append_x(state_b.clifford, 1)
    reset_a = state_a.reset([0, 1])
    reset_b = state_b.reset([0, 1])
    assert np.array_equal(reset_a.clifford.tableau, reset_b.clifford.tableau)

def test_reset_subset_qubit_is_zero_state_s0_6():
    """After resetting a qubit, measuring it should yield 0 deterministically."""
    state = _make_state(2, seed=7)
    _append_x(state.clifford, 0)
    reset_state = state.reset([0])
    for _ in range(10):
        outcome = reset_state._measure_and_update(0, 0)
        assert outcome == 0

def test_reset_empty_qargs_returns_copy_s0_7():
    """reset with an empty qargs list should return an equivalent copy."""
    state = _make_state(2, seed=11)
    _append_x(state.clifford, 0)
    original_tableau = state.clifford.tableau.copy()
    reset_state = state.reset([])
    assert isinstance(reset_state, StabilizerState)
    assert reset_state.clifford.num_qubits == 2
    assert np.array_equal(reset_state.clifford.tableau, original_tableau)
    assert np.array_equal(state.clifford.tableau, original_tableau)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators import Clifford

def _make_state_s1(num_qubits=2, seed=1234):
    """Helper to build a StabilizerState with a deterministic RNG."""
    cliff = Clifford(np.eye(2 * num_qubits, dtype=bool))
    state = StabilizerState(cliff)
    state.seed(seed)
    return state

def test_measure_all_returns_outcome_and_state_s1_1():
    state = _make_state_s1(2)
    outcome, post = state.measure()
    assert isinstance(outcome, str)
    assert len(outcome) == 2
    assert set(outcome).issubset({'0', '1'})
    assert isinstance(post, StabilizerState)
    assert state.clifford.num_qubits == 2

def test_measure_subset_qargs_s1_2():
    state = _make_state_s1(3)
    outcome, post = state.measure([0, 2])
    assert isinstance(outcome, str)
    assert len(outcome) == 2
    assert set(outcome).issubset({'0', '1'})
    assert isinstance(post, StabilizerState)
    assert post.clifford.num_qubits == 3

def test_measure_single_qubit_s1_3():
    state = _make_state_s1(1)
    outcome, post = state.measure([0])
    assert outcome in ('0', '1')
    assert isinstance(post, StabilizerState)

def test_measure_deterministic_with_seed_s1_4():
    state1 = _make_state_s1(3, seed=42)
    state2 = _make_state_s1(3, seed=42)
    out1, _ = state1.measure()
    out2, _ = state2.measure()
    assert out1 == out2

def test_measure_does_not_mutate_original_s1_5():
    state = _make_state_s1(2, seed=7)
    original_clifford = state.clifford
    outcome, post = state.measure()
    assert post is not state
    assert state.clifford is original_clifford

def test_measure_outcome_length_matches_qargs_s1_6():
    state = _make_state_s1(4)
    for qargs in ([0], [0, 1], [1, 2, 3], [0, 1, 2, 3]):
        outcome, _ = state.measure(qargs)
        assert len(outcome) == len(qargs)

def test_measure_post_state_is_stabilizer_state_s1_7():
    state = _make_state_s1(2)
    _, post = state.measure()
    assert isinstance(post, StabilizerState)
    assert post.clifford.num_qubits == state.clifford.num_qubits

def test_measure_repeated_calls_consistent_s1_8():
    state = _make_state_s1(2, seed=99)
    outcomes = set()
    for _ in range(20):
        outcome, _ = state.measure()
        outcomes.add(outcome)
    for o in outcomes:
        assert len(o) == 2
        assert set(o).issubset({'0', '1'})

# === Segment 2 ===
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford, Pauli
from qiskit.circuit import QuantumCircuit

def test_init_from_stabilizer_state_s2_1():
    """Test initialization from another StabilizerState shares data."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state1 = StabilizerState(qc)
    state2 = StabilizerState(state1)
    assert state2._data == state1._data
    assert state2.num_qubits == 2

def test_init_from_clifford_s2_2():
    """Test initialization from a Clifford object."""
    cliff = Clifford(QuantumCircuit(2))
    state = StabilizerState(cliff)
    assert isinstance(state._data, Clifford)
    assert state.num_qubits == 2

def test_init_from_pauli_s2_3():
    """Test initialization from a Pauli object."""
    pauli = Pauli('XZ')
    state = StabilizerState(pauli)
    assert isinstance(state._data, Clifford)
    assert state.num_qubits == 2

def test_init_from_quantum_circuit_s2_4():
    """Test initialization from a QuantumCircuit."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    state = StabilizerState(qc)
    assert isinstance(state._data, Clifford)
    assert state.num_qubits == 3

def test_init_from_instruction_s2_5():
    """Test initialization from an Instruction."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    instr = qc.to_instruction()
    state = StabilizerState(instr)
    assert isinstance(state._data, Clifford)
    assert state.num_qubits == 2

def test_init_validate_false_s2_6():
    """Test initialization with validate=False."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc, validate=False)
    assert state.num_qubits == 2

def test_init_single_qubit_s2_7():
    """Test initialization with a single qubit circuit."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    assert state.num_qubits == 1

def test_init_empty_circuit_s2_8():
    """Test initialization with an empty circuit (zero qubits)."""
    qc = QuantumCircuit(0)
    state = StabilizerState(qc)
    assert state.num_qubits == 0

def test_init_from_stabilizer_state_preserves_identity_s2_9():
    """Test that initializing from a StabilizerState preserves the underlying data object."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state1 = StabilizerState(qc)
    state2 = StabilizerState(state1)
    assert state2._data is state1._data

def test_init_from_pauli_identity_s2_10():
    """Test initialization from an identity Pauli."""
    pauli = Pauli('II')
    state = StabilizerState(pauli)
    assert state.num_qubits == 2

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators import Clifford
from qiskit.quantum_info.states import Statevector

def _make_state_s3():
    """Create a StabilizerState without relying on from_label."""
    return StabilizerState(Clifford(np.eye(2, dtype=bool)))

def test_conjugate_returns_stabilizer_state_s3_1():
    """conjugate() should return a StabilizerState instance."""
    state = _make_state_s3()
    conj = state.conjugate()
    assert isinstance(conj, StabilizerState)

def test_conjugate_does_not_mutate_original_s3_2():
    """conjugate() should not modify the original state."""
    state = _make_state_s3()
    original_data = state._data.copy()
    _ = state.conjugate()
    assert np.array_equal(state._data, original_data)

def test_conjugate_returns_copy_s3_3():
    """conjugate() should return a distinct object, not the same instance."""
    state = _make_state_s3()
    conj = state.conjugate()
    assert conj is not state

def test_conjugate_involution_s3_4():
    """Conjugating twice should return the original state."""
    state = _make_state_s3()
    double_conj = state.conjugate().conjugate()
    assert np.allclose(state._data, double_conj._data)

def test_conjugate_preserves_clifford_data_s3_5():
    """The underlying Clifford data should be conjugated elementwise."""
    state = _make_state_s3()
    conj = state.conjugate()
    assert np.array_equal(conj._data, state._data.conjugate())

def test_conjugate_equality_with_original_for_real_data_s3_6():
    """For real Clifford data, conjugate should equal the original."""
    state = _make_state_s3()
    conj = state.conjugate()
    assert state == conj

def test_conjugate_returns_stabilizer_state_type_s3_7():
    """Ensure the returned object is exactly a StabilizerState."""
    state = _make_state_s3()
    conj = state.conjugate()
    assert type(conj) is StabilizerState

# === Segment 4 ===
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators import Clifford
from qiskit.circuit import QuantumCircuit

def _make_state_s4(label):
    """Create a StabilizerState from a computational basis label."""
    n = len(label)
    qc = QuantumCircuit(n)
    for i, bit in enumerate(reversed(label)):
        if bit == '1':
            qc.x(i)
    cliff = Clifford(qc)
    return StabilizerState(cliff)

def test_repr_basic_s4_1():
    """Test __repr__ on a simple stabilizer state."""
    state = _make_state_s4('0')
    result = repr(state)
    assert isinstance(result, str)
    assert result.startswith('StabilizerState(')
    assert result.endswith(')')

def test_repr_contains_labels_s4_2():
    """Test that __repr__ includes the S-mode labels of the underlying data."""
    state = _make_state_s4('0')
    expected_labels = state._data.to_labels(mode='S')
    assert repr(state) == f'StabilizerState({expected_labels})'

def test_repr_bell_state_s4_3():
    """Test __repr__ on a Bell state."""
    state = _make_state_s4('00')
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    cliff = Clifford(qc)
    bell = state.evolve(cliff)
    result = repr(bell)
    assert isinstance(result, str)
    assert result.startswith('StabilizerState(')
    assert result.endswith(')')
    expected_labels = bell._data.to_labels(mode='S')
    assert result == f'StabilizerState({expected_labels})'

def test_repr_consistency_s4_4():
    """Test that __repr__ is consistent across multiple calls."""
    state = _make_state_s4('0')
    r1 = repr(state)
    r2 = repr(state)
    assert r1 == r2

def test_repr_returns_string_s4_5():
    """Test that __repr__ always returns a string."""
    state = _make_state_s4('1')
    assert isinstance(repr(state), str)

def test_repr_contains_class_name_s4_6():
    """Test that __repr__ contains the class name."""
    state = _make_state_s4('0')
    assert 'StabilizerState' in repr(state)

def test_repr_matches_data_labels_s4_7():
    """Test that __repr__ matches the format with data labels."""
    state = _make_state_s4('0')
    labels = state._data.to_labels(mode='S')
    assert repr(state) == f'StabilizerState({labels})'

def test_repr_multiqubit_s4_8():
    """Test __repr__ on a multi-qubit stabilizer state."""
    state = _make_state_s4('000')
    result = repr(state)
    assert isinstance(result, str)
    assert result.startswith('StabilizerState(')
    assert result.endswith(')')
    labels = state._data.to_labels(mode='S')
    assert result == f'StabilizerState({labels})'

# === Segment 5 ===
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit import QuantumCircuit

def test_trace_reaches_is_valid_check_s5_1():
    """Test that StabilizerState.trace() executes the is_valid check at line 173.

    This test creates a valid stabilizer state and calls trace() on it,
    ensuring that the `if not self.is_valid():` branch at line 173 is reached.
    For a valid quantum state, the trace should be 1.0.
    """
    qc = QuantumCircuit(1)
    state = StabilizerState(qc)
    assert state.is_valid() is True
    result = state.trace()
    assert result == 1.0

def test_trace_multi_qubit_valid_state_s5_2():
    """Test trace() on a multi-qubit valid stabilizer state reaches line 173."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.s(2)
    state = StabilizerState(qc)
    assert state.is_valid() is True
    result = state.trace()
    assert result == 1.0

def test_trace_from_clifford_s5_3():
    """Test trace() on a StabilizerState constructed from a Clifford reaches line 173."""
    from qiskit.quantum_info.operators.symplectic import Clifford
    cliff = Clifford(QuantumCircuit(2))
    state = StabilizerState(cliff)
    assert state.is_valid() is True
    result = state.trace()
    assert result == 1.0

# === Segment 6 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Pauli

def test_expectation_value_pauli_reaches_num_anti_check_s6_1():
    """Test that _expectation_value_pauli reaches the num_anti check at line 326.

    The target line is inside the loop ``for p in range(num_qubits)``.  To reach
    it we need a StabilizerState with at least one qubit and a call to
    ``expectation_value`` with a Pauli operator so that the private helper
    ``_expectation_value_pauli`` is invoked and the loop body executes.
    """
    qc = QuantumCircuit(1)
    state = StabilizerState(qc)
    assert state.clifford.num_qubits == 1
    assert state.expectation_value(Pauli('Z')) == 1
    assert state.expectation_value(Pauli('X')) == 0
    assert state.expectation_value(Pauli('Y')) == 0
    qc2 = QuantumCircuit(2)
    state2 = StabilizerState(qc2)
    assert state2.clifford.num_qubits == 2
    assert state2.expectation_value(Pauli('ZZ')) == 1
    assert state2.expectation_value(Pauli('XX')) == 0
    assert state2.expectation_value(Pauli('ZI')) == 1
    assert state2.expectation_value(Pauli('IX')) == 0
    qc3 = QuantumCircuit(3)
    qc3.h(0)
    qc3.cx(0, 1)
    qc3.cx(1, 2)
    state3 = StabilizerState(qc3)
    assert state3.clifford.num_qubits == 3
    assert state3.expectation_value(Pauli('XXX')) == 1
    assert state3.expectation_value(Pauli('ZII')) == 0

# === Segment 7 ===
import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info.states.stabilizerstate import StabilizerState

def test_probabilities_reaches_qargs_none_branch_s7_1():
    """Exercise StabilizerState.probabilities with default qargs=None.

    This drives execution through line 409 (probabilities_dict call) and
    into line 410 (`if qargs is None:`), which is the target line.
    """
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    probs = state.probabilities()
    assert isinstance(probs, np.ndarray)
    assert probs.shape == (4,)
    assert np.isclose(np.sum(probs), 1.0)
    assert np.isclose(probs[0], 0.5)
    assert np.isclose(probs[3], 0.5)
    assert np.isclose(probs[1], 0.0)
    assert np.isclose(probs[2], 0.0)

def test_probabilities_with_explicit_qargs_and_decimals_s7_2():
    """Companion test: explicit qargs/decimals still reaches the branch check."""
    qc = QuantumCircuit(2)
    qc.h(0)
    state = StabilizerState(qc)
    probs = state.probabilities(qargs=[0], decimals=5)
    assert isinstance(probs, np.ndarray)
    assert probs.shape == (2,)
    assert np.isclose(np.sum(probs), 1.0)
    assert np.isclose(probs[0], 0.5)
    assert np.isclose(probs[1], 0.5)

# === Segment 8 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford

def test_expand_with_non_stabilizer_state_s8_1():
    """Exercise StabilizerState.expand when `other` is not a StabilizerState.

    This forces execution of the branch:
        if not isinstance(other, StabilizerState):
            other = StabilizerState(other)   # target line
    """
    state = StabilizerState(QuantumCircuit(1))
    other_circuit = QuantumCircuit(1)
    other_circuit.h(0)
    assert not isinstance(other_circuit, StabilizerState)
    result = state.expand(other_circuit)
    assert isinstance(result, StabilizerState)
    expected = state.expand(StabilizerState(other_circuit))
    assert result == expected
    clifford = Clifford(QuantumCircuit(1))
    assert not isinstance(clifford, StabilizerState)
    result_clifford = state.expand(clifford)
    assert isinstance(result_clifford, StabilizerState)
    assert result_clifford == state.expand(StabilizerState(clifford))

# === Segment 9 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Pauli

def test_expectation_value_pauli_with_qargs_s9_1():
    """Exercise _expectation_value_pauli with a non-None qargs argument.

    The default value of ``qargs`` is ``None``, which causes the method to
    take the ``if qargs is None`` branch.  Passing an explicit list forces
    execution of the ``else`` branch (line 308: ``qubits = qargs``).
    """
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    val_xx = state._expectation_value_pauli(Pauli('XX'), qargs=[0, 1])
    assert np.isclose(val_xx, 1.0)
    val_zz = state._expectation_value_pauli(Pauli('ZZ'), qargs=[0, 1])
    assert np.isclose(val_zz, 1.0)
    val_x0 = state._expectation_value_pauli(Pauli('X'), qargs=[0])
    assert np.isclose(val_x0, 0.0)
    val_z0 = state._expectation_value_pauli(Pauli('Z'), qargs=[0])
    assert np.isclose(val_z0, 0.0)
    val_xx_rev = state._expectation_value_pauli(Pauli('XX'), qargs=[1, 0])
    assert np.isclose(val_xx_rev, 1.0)

# === Segment 10 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info.states.stabilizerstate import StabilizerState

def test_equiv_returns_false_when_expectation_value_not_one_s10_1():
    """Reach line 390: commutation check passes but expectation value != 1.

    |0> has stabilizer Z, |1> has stabilizer -Z.  Z and -Z commute, so the
    commutation guard passes, but <0|(-Z)|0> = -1 != 1, forcing the early
    ``return False`` inside the loop.
    """
    state0 = StabilizerState(QuantumCircuit(1))
    qc = QuantumCircuit(1)
    qc.x(0)
    state1 = StabilizerState(qc)
    assert state0.num_qubits == state1.num_qubits == 1
    assert state0 != state1
    assert state0.equiv(state1) is False
    assert state1.equiv(state0) is False

def test_equiv_returns_false_multi_qubit_expectation_value_s10_2():
    """Multi-qubit variant reaching line 390.

    |00> vs |01>: the stabilizer generators of the two states all commute
    (they are the same Pauli strings up to sign), but the expectation value
    of the flipped generator on the first state is -1, not 1.
    """
    state00 = StabilizerState(QuantumCircuit(2))
    qc = QuantumCircuit(2)
    qc.x(1)
    state01 = StabilizerState(qc)
    assert state00.num_qubits == state01.num_qubits == 2
    assert state00.equiv(state01) is False
    assert state01.equiv(state00) is False

# === Segment 11 ===
import numpy as np
from qiskit.quantum_info.states.stabilizerstate import StabilizerState

def test_sample_memory_reaches_line_566_s11_1():
    """Calling sample_memory on a valid StabilizerState must reach the
    first executable line of the method body (``memory = []``)."""
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    shots = 64
    memory = state.sample_memory(shots)
    assert isinstance(memory, (list, np.ndarray))
    assert len(memory) == shots
    unique_outcomes = set(memory)
    assert unique_outcomes.issubset({'00', '11'})
    assert len(unique_outcomes) >= 1

def test_sample_memory_with_qargs_reaches_line_566_s11_2():
    """Exercise the qargs branch as well, ensuring line 566 is reached."""
    state = StabilizerState.from_stabilizer_list(['XXX', 'ZZI', 'IZZ'])
    shots = 32
    memory = state.sample_memory(shots, qargs=[0, 1])
    assert isinstance(memory, (list, np.ndarray))
    assert len(memory) == shots
    unique_outcomes = set(memory)
    assert unique_outcomes.issubset({'00', '11'})

# === Segment 12 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford

def test_rowsum_nondeterministic_reaches_line_665_s12_1():
    """Test that _rowsum_nondeterministic executes and reaches line 665."""
    clifford = Clifford(np.eye(4))
    assert clifford.num_qubits == 2
    assert clifford.x.shape == (4, 2)
    assert clifford.z.shape == (4, 2)
    assert clifford.phase.shape == (4,)
    StabilizerState._rowsum_nondeterministic(clifford, 0, 1)
    assert clifford.num_qubits == 2

# === Segment 13 ===
import numpy as np
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford

def test_purity_executes_validity_check_s13_1():
    """Calling purity() must evaluate the `if not self.is_valid():` line (line 187)."""
    state = StabilizerState(Clifford(np.eye(4)))
    assert state.is_valid() is True
    result = state.purity()
    assert result == 1.0

# === Segment 14 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import SparsePauliOp

def test_expectation_value_sparse_pauli_op_reaches_line_277_s14_1():
    """Execute line 277: ``if isinstance(oper, SparsePauliOp):``.

    The target line is only reached when ``oper`` is *not* a ``Pauli``
    instance (otherwise line 274 short-circuits and returns at line 275).
    Passing a ``SparsePauliOp`` makes line 274 evaluate to False and
    therefore line 277 is executed.
    """
    qc = QuantumCircuit(1)
    state = StabilizerState(qc)
    assert state.clifford.num_qubits == 1
    sparse_op = SparsePauliOp.from_list([('Z', 1.0)])
    assert not isinstance(sparse_op, type(None))
    result = state.expectation_value(sparse_op)
    assert result == 1
    qc2 = QuantumCircuit(2)
    state2 = StabilizerState(qc2)
    sparse_op2 = SparsePauliOp.from_list([('ZZ', 1.0), ('XX', 0.5)])
    result2 = state2.expectation_value(sparse_op2)
    assert result2 == 1

# === Segment 15 ===
import numpy as np
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford

def test_multiply_raises_not_implemented_s15_1():
    """Multiplying a StabilizerState by a scalar should raise NotImplementedError (line 161)."""
    state = StabilizerState(Clifford(np.eye(4)))
    with pytest.raises(NotImplementedError, match='does not support scalar multiplication'):
        _ = state * 2.0

# === Segment 16 ===
import numpy as np
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford

def test_tensor_executes_copy_s16_1():
    """Test that tensor() executes the ret = self.copy() line (line 215)."""
    state = StabilizerState(Clifford(np.eye(2)))
    other = StabilizerState(Clifford(np.eye(2)))
    result = state.tensor(other)
    assert isinstance(result, StabilizerState)
    assert result.clifford.num_qubits == 2

# === Segment 17 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford

def test_expectation_value_invalid_operator_raises_s17_1():
    """Passing a non-Pauli/non-SparsePauliOp to expectation_value must raise QiskitError (line 283)."""
    state = StabilizerState(Clifford(np.eye(2)))
    with pytest.raises(QiskitError) as exc_info:
        state.expectation_value('not a pauli')
    assert 'not a Pauli or SparsePauliOp' in str(exc_info.value)

# === Segment 18 ===
from qiskit import QuantumCircuit
from qiskit.quantum_info.states.stabilizerstate import StabilizerState

def test_equiv_converts_non_stabilizer_state_argument_s18_1():
    """Execute line 364: `other = StabilizerState(other)`.

    Passing a ``QuantumCircuit`` (not a ``StabilizerState``) to ``equiv``
    forces the ``isinstance`` guard to fail, so the method converts the
    argument via ``StabilizerState(other)`` before comparing.
    """
    state = StabilizerState(QuantumCircuit(1))
    same_circuit = QuantumCircuit(1)
    assert not isinstance(same_circuit, StabilizerState)
    assert state.equiv(same_circuit) is True
    flipped_circuit = QuantumCircuit(1)
    flipped_circuit.x(0)
    assert not isinstance(flipped_circuit, StabilizerState)
    assert state.equiv(flipped_circuit) is False

# === Segment 19 ===
from qiskit import QuantumCircuit
from qiskit.quantum_info.states.stabilizerstate import StabilizerState

def test_equiv_returns_false_when_num_qubits_differ_s19_1():
    """Execute line 370: ``return False`` when qubit counts differ.

    ``equiv`` first checks that ``other`` is a ``StabilizerState`` (it is),
    then compares ``other.num_qubits`` against ``self.num_qubits``.  By
    constructing two stabilizer states on different numbers of qubits, the
    guard ``if other.num_qubits != num_qubits`` evaluates to True and the
    early ``return False`` on line 370 is executed.
    """
    state1 = StabilizerState(QuantumCircuit(1))
    state2 = StabilizerState(QuantumCircuit(2))
    assert isinstance(state1, StabilizerState)
    assert isinstance(state2, StabilizerState)
    assert state1.num_qubits == 1
    assert state2.num_qubits == 2
    assert state1.equiv(state2) is False
    assert state2.equiv(state1) is False

# === Segment 20 ===
import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info.states.stabilizerstate import StabilizerState

def test_measure_and_update_reaches_rowsum_nondeterministic_s20_1():
    """Exercise _measure_and_update reaching line 615 (_rowsum_nondeterministic).

    The state (|01> + |10>)/sqrt(2) has stabilizers XX and YY. Both
    stabilizer generators have an X component on qubit 0, so when
    measuring qubit 0, the loop at line 612 will find a row i (other
    than the first row with X on qubit 0) that satisfies the condition
    at line 614, executing line 615.
    """
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.x(0)
    state = StabilizerState(qc)
    result = state.measure([0])
    assert isinstance(result, tuple)

# === Segment 21 ===
import numpy as np
import pytest
from qiskit.quantum_info import StabilizerState, Clifford, Pauli

def test_measure_and_update_deterministic_and_random_s21_1():
    state = StabilizerState(Clifford(np.eye(4)))
    outcome = state._measure_and_update(0, 0)
    assert outcome in (0, 1)
    state2 = StabilizerState(Clifford(np.eye(4)))
    from qiskit.quantum_info.operators.symplectic.clifford_circuits import _append_h
    _append_h(state2.clifford, 0)
    outcome2 = state2._measure_and_update(0, 1)
    assert outcome2 in (0, 1)

def test_measure_and_update_returns_int_s21_2():
    state = StabilizerState(Clifford(np.eye(2)))
    result = state._measure_and_update(0, 0)
    assert isinstance(result, (int, np.integer))

# === Segment 22 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.stabilizerstate import StabilizerState

def test_phase_exponent_invalid_rowsum_raises_s22_1():
    """_phase_exponent should raise QiskitError when the computed phase is 2.

    The formula in ``_phase_exponent`` is::

        phase = (x2 * z1 * (1 + 2*z2 + 2*x1)
                 - x1 * z2 * (1 + 2*z1 + 2*x2)) % 4

    For valid tableau bits (0/1) the result is always in {0, 1, 3}, so the
    ``phase == 2`` branch is a defensive check.  Calling the static method
    directly with ``(x1, z1, x2, z2) = (0, 1, 2, 0)`` yields::

        A = 2 * 1 * (1 + 0 + 0) = 2
        B = 0 * 0 * (...)       = 0
        phase = (2 - 0) % 4     = 2

    which must trigger the ``QiskitError`` on line 633.
    """
    with pytest.raises(QiskitError, match='Invalid rowsum phase exponent'):
        StabilizerState._phase_exponent(0, 1, 2, 0)
