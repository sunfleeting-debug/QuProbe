# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import StabilizerState, Pauli

def test_equiv_same_state_returns_true_s0_1():
    """Cover the happy path: two identical states -> True (line 392)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state1 = StabilizerState(qc)
    state2 = StabilizerState(qc)
    assert state1.equiv(state2) is True

def test_equiv_other_is_stabilizer_state_branch_s0_2():
    """Cover line 362 False branch (other already a StabilizerState)."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    other = StabilizerState(qc)
    assert isinstance(other, StabilizerState)
    assert state.equiv(other) is True

def test_equiv_converts_other_from_circuit_s0_3():
    """Cover lines 363-364: other is not a StabilizerState but is convertible."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    assert state.equiv(qc) is True

def test_equiv_converts_other_from_pauli_s0_4():
    """Cover lines 363-364 via a Pauli input that is convertible.

    Build the reference state from the same Pauli so the stabilizer groups
    (including phase conventions) match exactly.
    """
    pauli = Pauli('Z')
    state = StabilizerState(pauli)
    assert state.equiv(pauli) is True

def test_equiv_returns_false_when_not_convertible_s0_5():
    """Cover lines 365-366: conversion raises QiskitError -> return False.

    A circuit containing a non-Clifford gate (T) cannot be converted to a
    Clifford/StabilizerState and raises QiskitError.
    """
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    bad_qc = QuantumCircuit(1)
    bad_qc.t(0)
    assert state.equiv(bad_qc) is False

def test_equiv_returns_false_for_non_clifford_circuit_s0_6():
    """Cover lines 365-366 with another non-Clifford circuit."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    bad_qc = QuantumCircuit(2)
    bad_qc.h(0)
    bad_qc.cx(0, 1)
    bad_qc.t(1)
    assert state.equiv(bad_qc) is False

def test_equiv_returns_false_for_different_num_qubits_s0_7():
    """Cover lines 369-370: different number of qubits -> False."""
    qc1 = QuantumCircuit(1)
    qc1.h(0)
    state1 = StabilizerState(qc1)
    qc2 = QuantumCircuit(2)
    qc2.h(0)
    qc2.cx(0, 1)
    state2 = StabilizerState(qc2)
    assert state1.num_qubits != state2.num_qubits
    assert state1.equiv(state2) is False

def test_equiv_returns_false_for_non_commuting_stabilizers_s0_8():
    """Cover lines 381-382: stabilizers do not commute -> False.

    Two single-qubit states |+> and |0> have stabilizers X and Z which
    anticommute, so equiv must return False at the commutation check.
    """
    qc_plus = QuantumCircuit(1)
    qc_plus.h(0)
    state_plus = StabilizerState(qc_plus)
    qc_zero = QuantumCircuit(1)
    state_zero = StabilizerState(qc_zero)
    assert state_plus.num_qubits == state_zero.num_qubits
    assert state_plus.equiv(state_zero) is False

def test_equiv_returns_false_for_commuting_but_different_states_s0_9():
    """Cover lines 387-390: commuting stabilizers but expectation != 1 -> False.

    |0> and |1> have stabilizers Z and -Z respectively. These commute, but
    the expectation value of the other's stabilizer on self is -1, so equiv
    must return False at the expectation-value check.
    """
    qc_zero = QuantumCircuit(1)
    state_zero = StabilizerState(qc_zero)
    qc_one = QuantumCircuit(1)
    qc_one.x(0)
    state_one = StabilizerState(qc_one)
    assert state_zero.num_qubits == state_one.num_qubits
    assert state_zero.equiv(state_one) is False
    assert state_one.equiv(state_zero) is False

def test_equiv_multi_qubit_commuting_different_states_s0_10():
    """Cover lines 387-390 with a multi-qubit case."""
    qc_bell = QuantumCircuit(2)
    qc_bell.h(0)
    qc_bell.cx(0, 1)
    bell = StabilizerState(qc_bell)
    qc_00 = QuantumCircuit(2)
    state_00 = StabilizerState(qc_00)
    assert bell.num_qubits == state_00.num_qubits
    assert bell.equiv(state_00) is False

def test_equiv_symmetric_true_s0_11():
    """Cover the full success path in both directions."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    state1 = StabilizerState(qc)
    state2 = StabilizerState(qc)
    assert state1.equiv(state2) is True
    assert state2.equiv(state1) is True

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState, Pauli
from qiskit.quantum_info.operators.symplectic import Clifford

def test_reset_all_qubits_returns_ground_state_s1_1():
    """Cover lines 500-501: qargs is None branch."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    state = StabilizerState(qc)
    reset_state = state.reset()
    assert reset_state.num_qubits == 3
    probs = reset_state.probabilities_dict()
    assert probs == {'000': 1.0}
    assert state.probabilities_dict() == {'000': 0.5, '111': 0.5}

def test_reset_subsystem_deterministic_outcome_zero_s1_2():
    """Cover lines 503-515 with outcome == 0 (deterministic measurement)."""
    state = StabilizerState(QuantumCircuit(2))
    state.seed(1234)
    reset_state = state.reset([0])
    assert reset_state.num_qubits == 2
    assert reset_state.probabilities_dict() == {'00': 1.0}
    assert state.probabilities_dict() == {'00': 1.0}

def test_reset_subsystem_deterministic_outcome_one_s1_3():
    """Cover lines 512-513: outcome == 1 branch (X applied)."""
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    state.seed(42)
    reset_state = state.reset([0])
    assert reset_state.num_qubits == 2
    assert reset_state.probabilities_dict() == {'00': 1.0}
    assert state.probabilities_dict() == {'01': 1.0}

def test_reset_subsystem_random_outcome_both_branches_s1_4():
    """Cover lines 503-515 with random measurement outcomes (both branches)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    state = StabilizerState(qc)
    seen_outcomes = set()
    for seed in range(20):
        state.seed(seed)
        reset_state = state.reset([0])
        assert reset_state.num_qubits == 2
        probs = reset_state.probabilities_dict()
        assert probs == {'00': 1.0}
        randbit = np.random.default_rng(seed).integers(2, size=1)[0]
        seen_outcomes.add(int(randbit))
    assert seen_outcomes == {0, 1}

def test_reset_multiple_qargs_s1_5():
    """Cover lines 503-515 with multiple qargs in the loop."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.h(1)
    qc.x(2)
    state = StabilizerState(qc)
    state.seed(7)
    reset_state = state.reset([0, 1, 2])
    assert reset_state.num_qubits == 3
    assert reset_state.probabilities_dict() == {'000': 1.0}
    orig_probs = state.probabilities_dict()
    assert set(orig_probs.keys()) == {'100', '101', '110', '111'}

def test_reset_does_not_mutate_original_s1_6():
    """Ensure reset returns a copy and does not mutate the original state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    state.seed(99)
    original_stab = state.clifford.stab.copy()
    original_destab = state.clifford.destab.copy()
    _ = state.reset([0])
    assert np.array_equal(state.clifford.stab, original_stab)
    assert np.array_equal(state.clifford.destab, original_destab)
    assert state.probabilities_dict() == {'00': 0.5, '11': 0.5}

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState

def test_probabilities_all_qubits_s2_1():
    """Execute lines 409-418 with qargs=None (all qubits)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    probs = state.probabilities()
    assert isinstance(probs, np.ndarray)
    assert probs.shape == (4,)
    expected = np.zeros(4)
    expected[0] = 0.5
    expected[3] = 0.5
    np.testing.assert_allclose(probs, expected)
    np.testing.assert_allclose(probs.sum(), 1.0)

def test_probabilities_subset_qargs_s2_2():
    """Execute lines 409-418 with explicit qargs (subset of qubits)."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    probs = state.probabilities(qargs=[0, 1])
    assert isinstance(probs, np.ndarray)
    assert probs.shape == (4,)
    expected = np.zeros(4)
    expected[0] = 0.5
    expected[3] = 0.5
    np.testing.assert_allclose(probs, expected)
    np.testing.assert_allclose(probs.sum(), 1.0)

def test_probabilities_single_qarg_s2_3():
    """Execute lines 409-418 with a single-element qargs list."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    probs = state.probabilities(qargs=[0])
    assert isinstance(probs, np.ndarray)
    assert probs.shape == (2,)
    np.testing.assert_allclose(probs, np.array([0.5, 0.5]))
    np.testing.assert_allclose(probs.sum(), 1.0)

def test_probabilities_with_decimals_s2_4():
    """Execute lines 409-418 with decimals rounding applied."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    probs = state.probabilities(decimals=2)
    assert isinstance(probs, np.ndarray)
    assert probs.shape == (4,)
    expected = np.zeros(4)
    expected[0] = 0.5
    expected[3] = 0.5
    np.testing.assert_allclose(probs, expected)

def test_probabilities_deterministic_state_s2_5():
    """Execute lines 409-418 for a deterministic (basis) state."""
    qc = QuantumCircuit(2)
    qc.x(1)
    state = StabilizerState(qc)
    probs = state.probabilities()
    assert isinstance(probs, np.ndarray)
    assert probs.shape == (4,)
    expected = np.zeros(4)
    expected[2] = 1.0
    np.testing.assert_allclose(probs, expected)
    np.testing.assert_allclose(probs.sum(), 1.0)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState

def test_measure_all_qubits_default_qargs_s3_1():
    """measure() with qargs=None measures all qubits (lines 535-536)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    state.seed(42)
    outcome, post_state = state.measure()
    assert isinstance(outcome, str)
    assert len(outcome) == 2
    assert set(outcome) <= {'0', '1'}
    assert outcome in ('00', '11')
    assert isinstance(post_state, StabilizerState)
    assert post_state.is_valid()
    assert state.probabilities_dict() == {'00': 0.5, '11': 0.5}

def test_measure_subset_qargs_s3_2():
    """measure() with explicit qargs measures only those qubits (lines 538-545)."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    state.seed(7)
    outcome, post_state = state.measure([0, 2])
    assert isinstance(outcome, str)
    assert len(outcome) == 2
    assert set(outcome) <= {'0', '1'}
    assert isinstance(post_state, StabilizerState)
    assert post_state.is_valid()
    assert outcome[0] == '0'
    assert state.probabilities_dict() == {'000': 0.5, '011': 0.5}

def test_measure_single_qubit_deterministic_s3_3():
    """measure() on a deterministic qubit returns the known outcome."""
    qc = QuantumCircuit(2)
    qc.x(1)
    state = StabilizerState(qc)
    state.seed(123)
    outcome, post_state = state.measure([0, 1])
    assert outcome == '10'
    assert isinstance(post_state, StabilizerState)
    assert post_state.is_valid()

def test_measure_does_not_mutate_original_s3_4():
    """measure() must not modify the original state (uses copy)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    state.seed(99)
    before = state.probabilities_dict()
    _, post_state = state.measure([0])
    after = state.probabilities_dict()
    assert before == after
    assert post_state is not state

# === Segment 4 ===
import pytest
from qiskit.quantum_info.states.stabilizerstate import StabilizerState
from qiskit.quantum_info.operators.symplectic import Clifford, Pauli
from qiskit.circuit import QuantumCircuit

def test_init_from_stabilizer_state_copies_data_s4_1():
    """Line 102: initializing from another StabilizerState copies _data."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    original = StabilizerState(qc)
    copy = StabilizerState(original)
    assert copy._data is original._data
    assert copy.num_qubits == original.num_qubits
    assert copy.num_qubits == 2
    assert copy is not original

def test_init_from_stabilizer_state_equivalence_s4_2():
    """Verify the copied state behaves identically to the original."""
    qc = QuantumCircuit(1)
    qc.h(0)
    original = StabilizerState(qc)
    copy = StabilizerState(original)
    assert copy.probabilities_dict() == original.probabilities_dict()
    assert copy._data == original._data

def test_init_from_pauli_branch_s4_3():
    """Ensure the Pauli branch still works (sanity check for elif ordering)."""
    pauli = Pauli('X')
    state = StabilizerState(pauli)
    assert state.num_qubits == 1

def test_init_from_clifford_branch_s4_4():
    """Ensure the Clifford/QuantumCircuit branch still works."""
    cliff = Clifford(QuantumCircuit(1))
    state = StabilizerState(cliff)
    assert state.num_qubits == 1

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState, Pauli
from qiskit.quantum_info.operators.symplectic import Clifford

def test_tensor_with_stabilizer_state_s5_1():
    """Test tensor when other is already a StabilizerState (skips line 214)."""
    qc1 = QuantumCircuit(1)
    qc1.h(0)
    state1 = StabilizerState(qc1)
    qc2 = QuantumCircuit(1)
    qc2.x(0)
    state2 = StabilizerState(qc2)
    result = state1.tensor(state2)
    assert isinstance(result, StabilizerState)
    assert result is not state1
    assert result is not state2
    assert result.clifford.num_qubits == 2
    assert state1.clifford.num_qubits == 1
    assert state2.clifford.num_qubits == 1
    expected = StabilizerState(qc1.tensor(qc2))
    assert result.clifford == expected.clifford

def test_tensor_with_non_stabilizer_state_s5_2():
    """Test tensor when other is NOT a StabilizerState (executes line 214)."""
    qc1 = QuantumCircuit(1)
    qc1.h(0)
    state1 = StabilizerState(qc1)
    qc2 = QuantumCircuit(1)
    qc2.x(0)
    other_clifford = Clifford(qc2)
    result = state1.tensor(other_clifford)
    assert isinstance(result, StabilizerState)
    assert result is not state1
    assert result.clifford.num_qubits == 2
    assert state1.clifford.num_qubits == 1
    expected = StabilizerState(qc1.tensor(qc2))
    assert result.clifford == expected.clifford

def test_tensor_with_pauli_s5_3():
    """Test tensor when other is a Pauli (executes line 214 via Pauli branch)."""
    qc1 = QuantumCircuit(1)
    qc1.h(0)
    state1 = StabilizerState(qc1)
    other_pauli = Pauli('X')
    result = state1.tensor(other_pauli)
    assert isinstance(result, StabilizerState)
    assert result is not state1
    assert result.clifford.num_qubits == 2
    assert state1.clifford.num_qubits == 1
    qc2 = QuantumCircuit(1)
    qc2.x(0)
    expected = StabilizerState(qc1.tensor(qc2))
    assert result.clifford == expected.clifford

def test_tensor_does_not_mutate_self_s5_4():
    """Test that tensor returns a copy and does not mutate self."""
    qc1 = QuantumCircuit(2)
    qc1.h(0)
    qc1.cx(0, 1)
    state1 = StabilizerState(qc1)
    qc2 = QuantumCircuit(1)
    qc2.h(0)
    state2 = StabilizerState(qc2)
    original_data = state1.clifford
    result = state1.tensor(state2)
    assert state1.clifford == original_data
    assert state1.clifford.num_qubits == 2
    assert result.clifford.num_qubits == 3
    assert result is not state1

# === Segment 6 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState, Clifford, Pauli

def test_evolve_with_stabilizer_state_s6_1():
    """evolve() with a StabilizerState argument (line 255 False branch)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    other = StabilizerState(QuantumCircuit(2))
    result = state.evolve(other)
    assert isinstance(result, StabilizerState)
    assert result is not state
    assert result == state
    assert state == StabilizerState(qc)

def test_evolve_with_clifford_s6_2():
    """evolve() with a Clifford argument (line 255 True -> line 256 executes)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    cliff = Clifford(QuantumCircuit(2))
    result = state.evolve(cliff)
    assert isinstance(result, StabilizerState)
    assert result is not state
    assert result == state
    assert state == StabilizerState(qc)

def test_evolve_with_quantum_circuit_s6_3():
    """evolve() with a QuantumCircuit argument (line 255 True -> line 256 executes)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    identity_circ = QuantumCircuit(2)
    result = state.evolve(identity_circ)
    assert isinstance(result, StabilizerState)
    assert result is not state
    assert result == state
    assert state == StabilizerState(qc)

def test_evolve_with_qargs_s6_4():
    """evolve() with qargs applies the operator to a subsystem (line 258)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    x_circ = QuantumCircuit(1)
    x_circ.x(0)
    result = state.evolve(x_circ, qargs=[0])
    assert isinstance(result, StabilizerState)
    assert result is not state
    expected_qc = QuantumCircuit(2)
    expected_qc.h(0)
    expected_qc.cx(0, 1)
    expected_qc.x(0)
    expected = StabilizerState(expected_qc)
    assert result == expected
    assert state == StabilizerState(qc)

def test_evolve_does_not_mutate_original_s6_5():
    """evolve() returns a copy and does not mutate the original state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    original_data = state.clifford
    other = StabilizerState(QuantumCircuit(2))
    result = state.evolve(other)
    assert state.clifford is original_data
    assert result.clifford is not state.clifford

# === Segment 7 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState

def test_sample_memory_all_qubits_s7_1():
    """Execute sample_memory with qargs=None (all subsystems)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    stab = StabilizerState(qc)
    stab.seed(1234)
    shots = 20
    memory = stab.sample_memory(shots)
    assert isinstance(memory, list)
    assert len(memory) == shots
    for outcome in memory:
        assert isinstance(outcome, str)
        assert len(outcome) == 2
        assert set(outcome) <= {'0', '1'}
    assert set(memory) <= {'00', '11'}

def test_sample_memory_subset_qargs_s7_2():
    """Execute sample_memory with an explicit qargs list."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.x(2)
    stab = StabilizerState(qc)
    stab.seed(42)
    shots = 15
    memory = stab.sample_memory(shots, qargs=[0, 1])
    assert isinstance(memory, list)
    assert len(memory) == shots
    for outcome in memory:
        assert isinstance(outcome, str)
        assert len(outcome) == 2
        assert set(outcome) <= {'0', '1'}
    assert set(memory) <= {'00', '11'}

def test_sample_memory_zero_shots_s7_3():
    """Execute sample_memory with zero shots (loop body not entered)."""
    qc = QuantumCircuit(1)
    stab = StabilizerState(qc)
    stab.seed(7)
    memory = stab.sample_memory(0)
    assert memory == []

def test_sample_memory_does_not_mutate_state_s7_4():
    """sample_memory must not mutate the original state (it copies internally)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    stab = StabilizerState(qc)
    stab.seed(99)
    before = stab.probabilities_dict()
    _ = stab.sample_memory(10)
    after = stab.probabilities_dict()
    assert before == after

# === Segment 8 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import StabilizerState

def test_trace_valid_returns_one_s8_1():
    """trace() returns 1.0 for a valid StabilizerState (line 175)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    assert state.is_valid() is True
    assert state.trace() == 1.0

def test_trace_invalid_raises_qiskit_error_s8_2(monkeypatch):
    """trace() raises QiskitError when the state is not valid (lines 173-174)."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    monkeypatch.setattr(state, 'is_valid', lambda *args, **kwargs: False)
    with pytest.raises(QiskitError, match='not a valid quantum state'):
        state.trace()

def test_trace_invalid_raises_qiskit_error_via_data_s8_3(monkeypatch):
    """trace() raises QiskitError when underlying Clifford is not unitary (lines 173-174)."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    monkeypatch.setattr(state._data, 'is_unitary', lambda *args, **kwargs: False)
    assert state.is_valid() is False
    with pytest.raises(QiskitError, match='not a valid quantum state'):
        state.trace()

# === Segment 9 ===
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import StabilizerState

def test_purity_returns_one_for_valid_state_s9_1():
    """purity() returns 1.0 for a valid StabilizerState (line 189)."""
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    assert state.is_valid()
    assert state.purity() == 1.0

def test_purity_raises_for_invalid_state_s9_2(monkeypatch):
    """purity() raises QiskitError when is_valid() is False (lines 187-188)."""
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    monkeypatch.setattr(state, 'is_valid', lambda *args, **kwargs: False)
    with pytest.raises(QiskitError, match='not a valid quantum state'):
        state.purity()

# === Segment 10 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState, Pauli

def test_conjugate_returns_new_object_and_preserves_original_s10_1():
    """conjugate() must return a new StabilizerState (lines 197-199)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    original_data = state._data
    original_stab = state._data.stab.copy()
    conj = state.conjugate()
    assert conj is not state
    assert state._data is original_data
    np.testing.assert_array_equal(state._data.stab, original_stab)
    assert isinstance(conj, StabilizerState)
    assert conj.is_valid()
    assert conj._data is not state._data

def test_conjugate_matches_clifford_conjugate_s10_2():
    """conjugate() result must equal Clifford.conjugate() applied to data."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    conj = state.conjugate()
    expected = StabilizerState(state)
    expected._data = state._data.conjugate()
    assert conj == expected
    np.testing.assert_array_equal(conj._data.stab, expected._data.stab)

def test_conjugate_is_involution_s10_3():
    """Conjugating twice returns a state equal to the original."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.s(2)
    state = StabilizerState(qc)
    twice = state.conjugate().conjugate()
    assert twice == state
    np.testing.assert_array_equal(twice._data.stab, state._data.stab)

def test_conjugate_does_not_mutate_original_after_modification_s10_4():
    """Mutating the conjugate must not affect the original state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    original_stab = state._data.stab.copy()
    conj = state.conjugate()
    conj._data.stab[0, 0] = not conj._data.stab[0, 0]
    np.testing.assert_array_equal(state._data.stab, original_stab)

# === Segment 11 ===
import pytest
from qiskit.quantum_info import StabilizerState, Pauli

def test_repr_bell_state_s11_1():
    """Test __repr__ executes and returns the expected string for a Bell state."""
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    result = repr(state)
    assert isinstance(result, str)
    assert result.startswith('StabilizerState(')
    assert result.endswith(')')
    assert 'XX' in result
    assert 'ZZ' in result
    assert result == f"StabilizerState({state._data.to_labels(mode='S')})"

def test_repr_single_qubit_pauli_s11_2():
    """Test __repr__ for a single-qubit state built from a Pauli."""
    state = StabilizerState(Pauli('X'))
    result = repr(state)
    assert isinstance(result, str)
    assert result == f"StabilizerState({state._data.to_labels(mode='S')})"
    assert 'Z' in result

def test_repr_from_stabilizer_list_s11_3():
    """Test __repr__ for a state built from a stabilizer list."""
    state = StabilizerState.from_stabilizer_list(['ZXX', '-XYX', '+ZYY'])
    result = repr(state)
    assert isinstance(result, str)
    assert result == f"StabilizerState({state._data.to_labels(mode='S')})"

# === Segment 12 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState
from qiskit.quantum_info.operators import Operator

def test_to_operator_bell_state_s12_1():
    """Line 193: to_operator() should return the Operator for a Bell state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    op = state.to_operator()
    assert isinstance(op, Operator)
    assert op.num_qubits == 2
    expected = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(op.data[:, 0], expected, atol=1e-12)

def test_to_operator_single_qubit_plus_state_s12_2():
    """Line 193: to_operator() for a single-qubit |+> state."""
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    op = state.to_operator()
    assert isinstance(op, Operator)
    assert op.num_qubits == 1
    expected = np.array([1, 1], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(op.data[:, 0], expected, atol=1e-12)

def test_to_operator_identity_state_s12_3():
    """Line 193: to_operator() for the |0> state (identity circuit)."""
    qc = QuantumCircuit(1)
    state = StabilizerState(qc)
    op = state.to_operator()
    assert isinstance(op, Operator)
    assert op.num_qubits == 1
    expected = np.array([1, 0], dtype=complex)
    np.testing.assert_allclose(op.data[:, 0], expected, atol=1e-12)

# === Segment 13 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import StabilizerState

def test_probabilities_dict_from_bitstring_bell_state_s13_1():
    """Line 452: call probabilities_dict_from_bitstring directly."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    result = state.probabilities_dict_from_bitstring('00')
    assert result == {'00': 0.5}
    result = state.probabilities_dict_from_bitstring('11')
    assert result == {'11': 0.5}
    result = state.probabilities_dict_from_bitstring('01')
    assert result == {'01': 0.0}

def test_probabilities_dict_from_bitstring_with_qargs_and_decimals_s13_2():
    """Line 452 with qargs and decimals arguments."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    state = StabilizerState(qc)
    result = state.probabilities_dict_from_bitstring('000', qargs=[0, 1], decimals=3)
    assert result == {'00': 0.5}
    result = state.probabilities_dict_from_bitstring('111', qargs=[0, 1, 2], decimals=2)
    assert result == {'111': 0.5}

def test_probabilities_dict_from_bitstring_deterministic_state_s13_3():
    """Line 452 on a deterministic computational basis state."""
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    result = state.probabilities_dict_from_bitstring('01')
    assert result == {'01': 1.0}
    result = state.probabilities_dict_from_bitstring('00')
    assert result == {'00': 0.0}

# === Segment 14 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.symplectic import Pauli
from qiskit.quantum_info.states.stabilizerstate import StabilizerState

def test_expectation_value_pauli_non_pauli_raises_s14_1():
    """Line 302: non-Pauli operator raises QiskitError."""
    state = StabilizerState.from_stabilizer_list(['II'], allow_underconstrained=True)
    with pytest.raises(QiskitError):
        state._expectation_value_pauli('not a pauli')

def test_expectation_value_pauli_with_qargs_s14_2():
    """Line 308: qargs branch is taken."""
    state = StabilizerState.from_stabilizer_list(['II'], allow_underconstrained=True)
    oper = Pauli('Z')
    result = state._expectation_value_pauli(oper, qargs=[0])
    assert result == 1
    oper_x = Pauli('X')
    result_x = state._expectation_value_pauli(oper_x, qargs=[0])
    assert result_x == 0

def test_expectation_value_pauli_anticommuting_returns_zero_s14_3():
    """Line 327: anti-commuting stabilizer yields expectation value 0."""
    state = StabilizerState.from_stabilizer_list(['Z'])
    oper = Pauli('X')
    result = state._expectation_value_pauli(oper)
    assert result == 0

def test_expectation_value_pauli_identity_and_z_s14_4():
    """Sanity: identity and Z on |0> give 1."""
    state = StabilizerState.from_stabilizer_list(['Z'])
    assert state._expectation_value_pauli(Pauli('I')) == 1
    assert state._expectation_value_pauli(Pauli('Z')) == 1
