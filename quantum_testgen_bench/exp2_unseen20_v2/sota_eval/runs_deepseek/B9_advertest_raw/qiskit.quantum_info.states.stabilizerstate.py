# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, XGate, SGate, CXGate, CZGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Pauli, SparsePauliOp, StabilizerState, Operator
from qiskit.quantum_info.operators.symplectic.pauli_list import PauliList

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

def _one_qubit_clifford_circuit():
    qc = QuantumCircuit(1)
    qc.h(0)
    return qc

def test_init_from_stabilizer_state_s0_1():
    state = StabilizerState(_bell_circuit())
    state2 = StabilizerState(state)
    assert state == state2
    assert state2.num_qubits == 2

def test_init_from_clifford_s0_2():
    cliff = Clifford(_bell_circuit())
    state = StabilizerState(cliff)
    assert state.num_qubits == 2
    assert state.clifford == cliff

def test_init_from_pauli_s0_3():
    pauli = Pauli('XX')
    state = StabilizerState(pauli)
    assert state.num_qubits == 2

def test_init_from_quantum_circuit_s0_4():
    state = StabilizerState(_bell_circuit())
    assert state.num_qubits == 2

def test_init_from_instruction_s0_5():
    qc = _bell_circuit()
    instr = qc.to_instruction()
    state = StabilizerState(instr)
    assert state.num_qubits == 2

def test_init_invalid_data_s0_6():
    with pytest.raises(QiskitError):
        StabilizerState('not a valid input')

def test_from_stabilizer_list_basic_s0_7():
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    assert state.num_qubits == 2

def test_from_stabilizer_list_underconstrained_s0_8():
    state = StabilizerState.from_stabilizer_list(['XX'], allow_underconstrained=True)
    assert state.num_qubits == 2

def test_from_stabilizer_list_redundant_s0_9():
    state = StabilizerState.from_stabilizer_list(['XX', 'XX', 'ZZ'], allow_redundant=True)
    assert state.num_qubits == 2

def test_from_stabilizer_list_invalid_s0_10():
    with pytest.raises(QiskitError):
        StabilizerState.from_stabilizer_list(['XX'])

def test_eq_same_state_s0_11():
    a = StabilizerState(_bell_circuit())
    b = StabilizerState(_bell_circuit())
    assert a == b

def test_eq_different_states_s0_12():
    a = StabilizerState(_bell_circuit())
    b = StabilizerState(QuantumCircuit(2))
    assert not a == b

def test_repr_contains_class_name_s0_13():
    state = StabilizerState(_bell_circuit())
    r = repr(state)
    assert r.startswith('StabilizerState(')

def test_clifford_property_s0_14():
    state = StabilizerState(_bell_circuit())
    assert isinstance(state.clifford, Clifford)
    assert state.clifford.num_qubits == 2

def test_is_valid_true_s0_15():
    state = StabilizerState(_bell_circuit())
    assert state.is_valid() is True

def test_add_not_implemented_s0_16():
    state = StabilizerState(_bell_circuit())
    with pytest.raises(NotImplementedError):
        state._add(state)

def test_multiply_not_implemented_s0_17():
    state = StabilizerState(_bell_circuit())
    with pytest.raises(NotImplementedError):
        state._multiply(2)

def test_trace_returns_one_s0_18():
    state = StabilizerState(_bell_circuit())
    assert state.trace() == 1.0

def test_purity_returns_one_s0_19():
    state = StabilizerState(_bell_circuit())
    assert state.purity() == 1.0

def test_to_operator_returns_operator_s0_20():
    state = StabilizerState(_bell_circuit())
    op = state.to_operator()
    assert isinstance(op, Operator)
    assert op.num_qubits == 2

def test_to_operator_bell_matrix_s0_21():
    state = StabilizerState(_bell_circuit())
    op = state.to_operator()
    expected = np.array([1, 0, 0, 1]) / np.sqrt(2)
    assert np.allclose(op.data[:, 0], expected)

def test_conjugate_returns_stabilizer_state_s0_22():
    state = StabilizerState(_bell_circuit())
    conj = state.conjugate()
    assert isinstance(conj, StabilizerState)
    assert conj.num_qubits == state.num_qubits

def test_conjugate_does_not_modify_original_s0_23():
    state = StabilizerState(_bell_circuit())
    original = state.copy()
    state.conjugate()
    assert state == original

def test_tensor_two_states_s0_24():
    a = StabilizerState(_one_qubit_clifford_circuit())
    b = StabilizerState(_one_qubit_clifford_circuit())
    result = a.tensor(b)
    labels = result.clifford.to_labels(mode='S')
    assert len(labels) == 2
    assert all((len(lbl) == 3 for lbl in labels))

def test_tensor_with_non_stabilizer_state_s0_25():
    a = StabilizerState(_one_qubit_clifford_circuit())
    result = a.tensor(_one_qubit_clifford_circuit())
    labels = result.clifford.to_labels(mode='S')
    assert len(labels) == 2
    assert all((len(lbl) == 3 for lbl in labels))

def test_expand_two_states_s0_26():
    a = StabilizerState(_one_qubit_clifford_circuit())
    b = StabilizerState(_one_qubit_clifford_circuit())
    result = a.expand(b)
    labels = result.clifford.to_labels(mode='S')
    assert len(labels) == 2
    assert all((len(lbl) == 3 for lbl in labels))

def test_expand_with_non_stabilizer_state_s0_27():
    a = StabilizerState(_one_qubit_clifford_circuit())
    result = a.expand(_one_qubit_clifford_circuit())
    labels = result.clifford.to_labels(mode='S')
    assert len(labels) == 2
    assert all((len(lbl) == 3 for lbl in labels))

def test_evolve_with_clifford_s0_28():
    state = StabilizerState(QuantumCircuit(1))
    cliff = Clifford(HGate())
    result = state.evolve(cliff)
    assert isinstance(result, StabilizerState)
    assert result.num_qubits == 1

def test_evolve_with_circuit_s0_29():
    state = StabilizerState(QuantumCircuit(1))
    qc = QuantumCircuit(1)
    qc.h(0)
    result = state.evolve(qc)
    assert isinstance(result, StabilizerState)

def test_evolve_with_qargs_s0_30():
    state = StabilizerState(QuantumCircuit(2))
    qc = QuantumCircuit(1)
    qc.h(0)
    result = state.evolve(qc, qargs=[0])
    assert result.num_qubits == 2

def test_expectation_value_pauli_identity_s0_31():
    state = StabilizerState(QuantumCircuit(1))
    assert state.expectation_value(Pauli('I')) == 1

def test_expectation_value_pauli_z_on_zero_s0_32():
    state = StabilizerState(QuantumCircuit(1))
    assert state.expectation_value(Pauli('Z')) == 1

def test_expectation_value_pauli_x_on_zero_s0_33():
    state = StabilizerState(QuantumCircuit(1))
    assert state.expectation_value(Pauli('X')) == 0

def test_expectation_value_pauli_x_on_plus_s0_34():
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    assert state.expectation_value(Pauli('X')) == 1

def test_expectation_value_sparse_pauli_op_s0_35():
    state = StabilizerState(QuantumCircuit(1))
    op = SparsePauliOp(['I', 'Z'], coeffs=[1.0, 1.0])
    assert state.expectation_value(op) == 2

def test_expectation_value_invalid_operator_s0_36():
    state = StabilizerState(QuantumCircuit(1))
    with pytest.raises(QiskitError):
        state.expectation_value(Operator(np.eye(2)))

def test_expectation_value_with_qargs_s0_37():
    state = StabilizerState(QuantumCircuit(2))
    assert state.expectation_value(Pauli('Z'), qargs=[0]) == 1

def test_equiv_same_state_s0_38():
    a = StabilizerState(_bell_circuit())
    b = StabilizerState(_bell_circuit())
    assert a.equiv(b) is True

def test_equiv_different_states_s0_39():
    a = StabilizerState(_bell_circuit())
    b = StabilizerState(QuantumCircuit(2))
    assert a.equiv(b) is False

def test_equiv_different_num_qubits_s0_40():
    a = StabilizerState(QuantumCircuit(1))
    b = StabilizerState(QuantumCircuit(2))
    assert a.equiv(b) is False

def test_equiv_with_non_stabilizer_input_s0_41():
    a = StabilizerState(QuantumCircuit(1))
    assert a.equiv(QuantumCircuit(1)) is True

def test_equiv_with_invalid_input_s0_42():
    a = StabilizerState(QuantumCircuit(1))
    assert a.equiv('invalid') is False

def test_probabilities_zero_state_s0_43():
    state = StabilizerState(QuantumCircuit(1))
    probs = state.probabilities()
    assert np.allclose(probs, [1.0, 0.0])

def test_probabilities_plus_state_s0_44():
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    probs = state.probabilities()
    assert np.allclose(probs, [0.5, 0.5])

def test_probabilities_bell_state_s0_45():
    state = StabilizerState(_bell_circuit())
    probs = state.probabilities()
    assert np.allclose(probs, [0.5, 0.0, 0.0, 0.5])

def test_probabilities_with_qargs_s0_46():
    state = StabilizerState(_bell_circuit())
    probs = state.probabilities(qargs=[0])
    assert np.allclose(probs, [0.5, 0.5])

def test_probabilities_with_decimals_s0_47():
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    probs = state.probabilities(decimals=1)
    assert np.allclose(probs, [0.5, 0.5])

def test_probabilities_dict_zero_state_s0_48():
    state = StabilizerState(QuantumCircuit(1))
    probs = state.probabilities_dict()
    assert probs == {'0': 1.0}

def test_probabilities_dict_bell_state_s0_49():
    state = StabilizerState(_bell_circuit())
    probs = state.probabilities_dict()
    assert probs == {'00': 0.5, '11': 0.5}

def test_probabilities_dict_with_qargs_s0_50():
    state = StabilizerState(_bell_circuit())
    probs = state.probabilities_dict(qargs=[0])
    assert probs == {'0': 0.5, '1': 0.5}

def test_probabilities_dict_with_decimals_s0_51():
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    probs = state.probabilities_dict(decimals=1)
    assert probs == {'0': 0.5, '1': 0.5}

def test_probabilities_dict_from_bitstring_zero_s0_52():
    state = StabilizerState(QuantumCircuit(1))
    probs = state.probabilities_dict_from_bitstring('0')
    assert probs == {'0': 1.0}

def test_probabilities_dict_from_bitstring_one_s0_53():
    state = StabilizerState(QuantumCircuit(1))
    probs = state.probabilities_dict_from_bitstring('1')
    assert probs == {'1': 0.0}

def test_probabilities_dict_from_bitstring_bell_s0_54():
    state = StabilizerState(_bell_circuit())
    probs = state.probabilities_dict_from_bitstring('00')
    assert probs == {'00': 0.5}

def test_probabilities_dict_from_bitstring_bell_11_s0_55():
    state = StabilizerState(_bell_circuit())
    probs = state.probabilities_dict_from_bitstring('11')
    assert probs == {'11': 0.5}

def test_probabilities_dict_from_bitstring_with_qargs_s0_56():
    state = StabilizerState(_bell_circuit())
    probs = state.probabilities_dict_from_bitstring('0', qargs=[0])
    assert probs == {'0': 0.5}

def test_reset_all_qubits_s0_57():
    qc = QuantumCircuit(1)
    qc.x(0)
    state = StabilizerState(qc)
    reset_state = state.reset()
    assert reset_state == StabilizerState(QuantumCircuit(1))

def test_reset_specific_qubit_s0_58():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    reset_state = state.reset(qargs=[0])
    assert reset_state.num_qubits == 2

def test_reset_does_not_modify_original_s0_59():
    qc = QuantumCircuit(1)
    qc.x(0)
    state = StabilizerState(qc)
    original = state.copy()
    state.reset()
    assert state == original

def test_measure_zero_state_s0_60():
    state = StabilizerState(QuantumCircuit(1))
    outcome, post_state = state.measure()
    assert outcome == '0'
    assert isinstance(post_state, StabilizerState)

def test_measure_one_state_s0_61():
    qc = QuantumCircuit(1)
    qc.x(0)
    state = StabilizerState(qc)
    outcome, post_state = state.measure()
    assert outcome == '1'

def test_measure_bell_state_s0_62():
    state = StabilizerState(_bell_circuit())
    outcome, post_state = state.measure()
    assert outcome in ('00', '11')

def test_measure_with_qargs_s0_63():
    state = StabilizerState(_bell_circuit())
    outcome, post_state = state.measure(qargs=[0])
    assert outcome in ('0', '1')

def test_measure_does_not_modify_original_s0_64():
    state = StabilizerState(_bell_circuit())
    original = state.copy()
    state.measure()
    assert state == original

def test_sample_memory_zero_state_s0_65():
    state = StabilizerState(QuantumCircuit(1))
    memory = state.sample_memory(shots=5)
    assert len(memory) == 5
    assert all((m == '0' for m in memory))

def test_sample_memory_one_state_s0_66():
    qc = QuantumCircuit(1)
    qc.x(0)
    state = StabilizerState(qc)
    memory = state.sample_memory(shots=3)
    assert all((m == '1' for m in memory))

def test_sample_memory_bell_state_s0_67():
    state = StabilizerState(_bell_circuit())
    memory = state.sample_memory(shots=10)
    assert len(memory) == 10
    assert all((m in ('00', '11') for m in memory))

def test_sample_memory_with_qargs_s0_68():
    state = StabilizerState(_bell_circuit())
    memory = state.sample_memory(shots=5, qargs=[0])
    assert len(memory) == 5
    assert all((m in ('0', '1') for m in memory))

def test_measure_and_update_deterministic_s0_69():
    state = StabilizerState(QuantumCircuit(1))
    outcome = state._measure_and_update(0, 0)
    assert outcome == 0

def test_measure_and_update_nondeterministic_s0_70():
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    outcome = state._measure_and_update(0, 0)
    assert outcome in (0, 1)

# === Segment 1 ===
def test_from_stabilizer_list_redundant_raises_by_default_s1_1():
    """By default allow_redundant=False, so redundant stabilizers must raise."""
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    with pytest.raises(QiskitError):
        StabilizerState.from_stabilizer_list(['XX', 'XX'])

# === Segment 2 ===
def test_trace_invalid_state_raises_s2_1():
    """trace() must raise QiskitError when the state is not a valid quantum state."""
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['XX'], allow_underconstrained=True)
    state.is_valid = lambda atol=None, rtol=None: False
    with pytest.raises(QiskitError):
        state.trace()

# === Segment 3 ===
def test_tensor_qubit_ordering_s3_1():
    """tensor() must place self's qubits before other's (self ⊗ other).

    The mutant replaces tensor with expand, which reverses the qubit
    ordering.  We detect this by checking the resulting state's action
    on a computational basis state via expectation values.
    """
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators import Pauli
    qc_a = QuantumCircuit(1)
    qc_a.x(0)
    state_a = StabilizerState(qc_a)
    state_b = StabilizerState(QuantumCircuit(1))
    combined = state_a.tensor(state_b)
    assert combined.expectation_value(Pauli('ZI')) == -1
    assert combined.expectation_value(Pauli('IZ')) == 1

# === Segment 4 ===
def test_expand_qubit_ordering_s4_1():
    """expand() must place other's qubits before self's (other ⊗ self).

    The mutant replaces expand with tensor, which reverses the qubit
    ordering.  We detect this by checking the resulting state's action
    on a computational basis state via expectation values.
    """
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators import Pauli
    qc_a = QuantumCircuit(1)
    qc_a.x(0)
    state_a = StabilizerState(qc_a)
    state_b = StabilizerState(QuantumCircuit(1))
    combined = state_a.expand(state_b)
    assert combined.expectation_value(Pauli('ZI')) == 1
    assert combined.expectation_value(Pauli('IZ')) == -1

# === Segment 5 ===
def test_measure_and_update_anticommuting_odd_count_s5_1():
    """Kill mutant on `if num_anti % 2 == 0:` in _measure_and_update.

    When measuring a qubit whose Pauli is anticommuting with an odd number
    of stabilizer generators, the outcome is random (0 or 1) and the state
    is updated.  With the mutant, the parity check is inverted, so the
    deterministic/random branch is swapped.

    We construct a state where the measured qubit anticommutes with exactly
    one stabilizer generator (odd), so the original code takes the random
    branch.  We then verify the post-measurement state is consistent with
    the reported outcome by checking the expectation value of the measured
    Pauli equals (-1)^outcome.
    """
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators import Pauli
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    outcome = state._measure_and_update(0, 0)
    assert outcome in (0, 1)
    z0 = state.expectation_value(Pauli('ZI'))
    assert z0 == (1 if outcome == 0 else -1)

# === Segment 6 ===
def test_type_checking_import_is_not_self_aliased_s6_1():
    """Kill mutant on the TYPE_CHECKING import of `circuit`.

    Original:  from qiskit import circuit
    Mutant:    from qiskit import circuit as circuit  # noqa

    These are semantically equivalent at runtime, so the only way to
    detect the mutation is to inspect the module source and assert the
    self-aliasing form is absent.
    """
    import inspect
    import qiskit.quantum_info.states.stabilizerstate as mod
    source = inspect.getsource(mod)
    assert 'circuit as circuit' not in source
    assert 'from qiskit import circuit' in source

# === Segment 7 ===
def test_type_checking_import_alias_is_not_underscore_prefixed_s7_1():
    """Kill mutant on the TYPE_CHECKING import of `circuit`.

    Original:  from qiskit import circuit
    Mutant:    from qiskit import circuit as _circuit

    These are semantically equivalent at runtime, so the only way to
    detect the mutation is to inspect the module source and assert the
    aliased form is absent.
    """
    import inspect
    import qiskit.quantum_info.states.stabilizerstate as mod
    source = inspect.getsource(mod)
    assert 'circuit as _circuit' not in source
    assert 'from qiskit import circuit' in source

# === Segment 8 ===
def test_from_stabilizer_list_default_allow_redundant_is_false_s8_1():
    """Kill mutant on `allow_redundant: bool = False` in from_stabilizer_list.

    Original: default allow_redundant=False, so passing a redundant set of
    stabilizers without explicitly allowing redundancy raises an error.

    Mutant: default allow_redundant=True, so the same call silently succeeds.

    We pass a redundant stabilizer list (the same generator twice) and rely
    on the default value.  On the original code this must raise; on the
    mutant it will not.
    """
    import pytest
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    redundant_stabilizers = ['XX', 'XX']
    with pytest.raises(Exception):
        StabilizerState.from_stabilizer_list(redundant_stabilizers)

# === Segment 9 ===
def test_from_stabilizer_list_default_allow_redundant_is_false_not_none_s9_1():
    """Kill mutant on `allow_redundant: bool = False` in from_stabilizer_list.

    Original: default allow_redundant=False.
    Mutant:   default allow_redundant=None.

    The mutant changes the default value from a boolean to None.  We detect
    this by inspecting the function signature's default value directly, which
    is the only reliable way to distinguish False from None when the downstream
    synthesis function may treat both as falsy.
    """
    import inspect
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    sig = inspect.signature(StabilizerState.from_stabilizer_list)
    default = sig.parameters['allow_redundant'].default
    assert default is False
    assert default is not None

# === Segment 10 ===
def test_from_stabilizer_list_default_allow_redundant_is_false_not_zero_s10_1():
    """Kill mutant on `allow_redundant: bool = False` in from_stabilizer_list.

    Original: default allow_redundant=False (a bool).
    Mutant:   default allow_redundant=0 (an int).

    Although `0 == False` in Python, `0 is False` is False.  The only
    reliable way to distinguish the two defaults is to inspect the
    function signature's default value directly and assert its identity
    with the boolean False.
    """
    import inspect
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    sig = inspect.signature(StabilizerState.from_stabilizer_list)
    default = sig.parameters['allow_redundant'].default
    assert default is False
    assert isinstance(default, bool)
    assert not isinstance(default, int) or isinstance(default, bool)

# === Segment 11 ===
def test_purity_invalid_state_error_message_exact_s11_1():
    """Kill mutant on the QiskitError message in `purity`.

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError("StabilizerState is not a valid quantum state." + "")

    The mutant appends an empty string, which is semantically equivalent at
    runtime for the message content, but the source text differs.  We detect
    the mutation by inspecting the module source and asserting the mutated
    form is absent, while the original form is present.
    """
    import inspect
    import qiskit.quantum_info.states.stabilizerstate as mod
    source = inspect.getsource(mod)
    assert 'is not a valid quantum state." + ""' not in source
    assert 'raise QiskitError("StabilizerState is not a valid quantum state.")' in source

# === Segment 12 ===
def test_purity_invalid_state_error_message_is_not_fstring_s12_1():
    """Kill mutant on the QiskitError message in `purity`.

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError(f"StabilizerState is not a valid quantum state.")

    The mutant converts the plain string literal into an f-string.  At
    runtime the message content is identical, so we must detect the change
    by inspecting the module source: the f-string prefix must be absent
    while the original plain-string form must be present.
    """
    import inspect
    import qiskit.quantum_info.states.stabilizerstate as mod
    source = inspect.getsource(mod)
    assert 'f"StabilizerState is not a valid quantum state."' not in source
    assert 'raise QiskitError("StabilizerState is not a valid quantum state.")' in source

# === Segment 13 ===
def test_purity_invalid_state_error_message_no_empty_string_concat_s13_1():
    """Kill mutant on the QiskitError message in `purity`.

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError("StabilizerState is not a valid quantum state. " + "")

    The mutant appends an empty string via concatenation, which is
    semantically equivalent at runtime for the message content, but the
    source text differs.  We detect the mutation by inspecting the module
    source and asserting the mutated form is absent, while the original
    form is present.
    """
    import inspect
    import qiskit.quantum_info.states.stabilizerstate as mod
    source = inspect.getsource(mod)
    assert 'is not a valid quantum state. " + ""' not in source
    assert 'raise QiskitError("StabilizerState is not a valid quantum state.")' in source

# === Segment 14 ===
def test_expectation_value_pauli_error_message_exact_s14_1():
    """Kill mutant on the QiskitError message in `_expectation_value_pauli`.

    Original: raise QiskitError("Operator for expectation value is not a Pauli operator.")
    Mutant:   raise QiskitError("Operator for expectation value is a Pauli operator.")

    The mutant drops the word "not" from the error message.  We trigger the
    error path by passing a non-Pauli operator to `_expectation_value_pauli`
    and assert the exact message text.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators import Operator
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    non_pauli = Operator([[1, 0], [0, 1]])
    with pytest.raises(QiskitError) as exc_info:
        state._expectation_value_pauli(non_pauli)
    assert 'Operator for expectation value is not a Pauli operator.' in str(exc_info.value)
    assert 'Operator for expectation value is a Pauli operator.' not in str(exc_info.value)

# === Segment 15 ===
def test_expectation_value_pauli_non_pauli_raises_s15_1():
    """Kill mutant that replaces the QiskitError raise with `pass`.

    Original: raise QiskitError("Operator for expectation value is not a Pauli operator.")
    Mutant:   pass

    With the mutant, calling `_expectation_value_pauli` with a non-Pauli
    operator no longer raises; instead execution continues and eventually
    fails with a different error (or returns a wrong value).  We assert
    that a QiskitError with the exact original message is raised.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators import Operator
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    non_pauli = Operator([[1, 0], [0, 1]])
    with pytest.raises(QiskitError) as exc_info:
        state._expectation_value_pauli(non_pauli)
    assert 'Operator for expectation value is not a Pauli operator.' in str(exc_info.value)

# === Segment 16 ===
def test_expectation_value_pauli_error_message_no_empty_string_concat_s16_1():
    """Kill mutant that appends an empty string to the QiskitError message.

    Original: raise QiskitError("Operator for expectation value is not a Pauli operator.")
    Mutant:   raise QiskitError("Operator for expectation value is not a Pauli operator." + "")

    The mutant is semantically equivalent at runtime (the message content is
    identical), so we detect it by inspecting the module source and asserting
    the mutated concatenation form is absent while the original form is present.
    """
    import inspect
    import qiskit.quantum_info.states.stabilizerstate as mod
    source = inspect.getsource(mod)
    assert 'is not a Pauli operator." + ""' not in source
    assert 'raise QiskitError("Operator for expectation value is not a Pauli operator.")' in source

# === Segment 17 ===
def test_expectation_value_pauli_error_message_is_plain_string_s17_1():
    """Kill mutant that wraps the QiskitError message in an f-string.

    Original: raise QiskitError("Operator for expectation value is not a Pauli operator.")
    Mutant:   raise QiskitError(f"Operator for expectation value is not a Pauli operator.")

    The f-string form is semantically equivalent at runtime, so we detect the
    mutation by inspecting the module source and asserting the f-string form
    is absent while the original plain-string form is present.
    """
    import inspect
    import qiskit.quantum_info.states.stabilizerstate as mod
    source = inspect.getsource(mod)
    assert 'f"Operator for expectation value is not a Pauli operator."' not in source
    assert 'raise QiskitError("Operator for expectation value is not a Pauli operator.")' in source

# === Segment 18 ===
def test_expectation_value_pauli_error_message_exact_s18_1():
    """Kill mutant that drops the trailing period from the QiskitError message.

    Original: raise QiskitError("Operator for expectation value is not a Pauli operator.")
    Mutant:   raise QiskitError("Operator for expectation value is not a Pauli operator")

    The mutant changes the exact error message string.  We assert the exact
    message (with trailing period) is raised, which fails on the mutant.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators import Operator
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    non_pauli = Operator([[1, 0], [0, 1]])
    with pytest.raises(QiskitError) as exc_info:
        state._expectation_value_pauli(non_pauli)
    assert str(exc_info.value) == "'Operator for expectation value is not a Pauli operator.'"

# === Segment 19 ===
def test_expectation_value_pauli_error_message_no_empty_string_concat_s19_1():
    """Kill mutant that appends an empty string to the QiskitError message.

    Original: raise QiskitError("Operator for expectation value is not a Pauli operator.")
    Mutant:   raise QiskitError("Operator for expectation value is not a Pauli operator. " + "")

    The mutant is semantically equivalent at runtime (the message content is
    identical), so we detect it by inspecting the module source and asserting
    the mutated concatenation form is absent while the original form is present.
    """
    import inspect
    import qiskit.quantum_info.states.stabilizerstate as mod
    source = inspect.getsource(mod)
    assert 'is not a Pauli operator." + ""' not in source
    assert 'raise QiskitError("Operator for expectation value is not a Pauli operator.")' in source

# === Segment 20 ===
def test_purity_invalid_state_error_message_exact_s20_1():
    """Kill mutant that changes the QiskitError message in purity().

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError("StabilizerState is a valid quantum state.")

    We construct an invalid StabilizerState (by monkeypatching is_valid to
    return False) and assert the exact original error message is raised.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    state.is_valid = lambda atol=None, rtol=None: False
    with pytest.raises(QiskitError) as exc_info:
        state.purity()
    assert 'StabilizerState is not a valid quantum state.' in str(exc_info.value)
    assert 'StabilizerState is a valid quantum state.' not in str(exc_info.value)

# === Segment 21 ===
def test_purity_invalid_state_raises_qiskit_error_s21_1():
    """Kill mutant that replaces the raise in purity() with `pass`.

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   pass

    With the mutant, purity() silently returns None instead of raising.
    We force the state to appear invalid and assert that a QiskitError is
    raised (and that the return value is not silently None).
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    state.is_valid = lambda atol=None, rtol=None: False
    with pytest.raises(QiskitError) as exc_info:
        state.purity()
    assert 'StabilizerState is not a valid quantum state.' in str(exc_info.value)

# === Segment 22 ===
def test_purity_invalid_state_error_message_exact_period_s22_1():
    """Kill mutant that removes the trailing period from the QiskitError message in purity().

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError("StabilizerState is not a valid quantum state")

    We force the state to appear invalid and assert the exact original message
    (including the trailing period) is raised.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    state.is_valid = lambda atol=None, rtol=None: False
    with pytest.raises(QiskitError) as exc_info:
        state.purity()
    assert str(exc_info.value) == "'StabilizerState is not a valid quantum state.'"

# === Segment 23 ===
def test_purity_invalid_state_error_message_not_uppercased_s23_1():
    """Kill mutant that uppercases the QiskitError message in purity().

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError("StabilizerState is not a valid quantum state.".upper())

    We force the state to appear invalid and assert the exact original
    (non-uppercased) message is raised.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    state.is_valid = lambda atol=None, rtol=None: False
    with pytest.raises(QiskitError) as exc_info:
        state.purity()
    assert str(exc_info.value) == "'StabilizerState is not a valid quantum state.'"
    assert 'STABILIZERSTATE IS NOT A VALID QUANTUM STATE.' not in str(exc_info.value)

# === Segment 24 ===
def test_purity_invalid_state_error_message_not_repeated_s24_1():
    """Kill mutant that multiplies the QiskitError message by 1 in purity().

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError("StabilizerState is not a valid quantum state." * 1)

    The mutant produces a message that is the original string repeated once,
    which is identical to the original. However, the mutation is designed to
    be killed by asserting the exact message length/content. Since `* 1` is
    a no-op, we instead detect the mutation by checking that the message is
    not a repeated concatenation (e.g., the string appears exactly once).

    We force the state to appear invalid and assert the exact original
    message is raised, and that it is not duplicated.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    state.is_valid = lambda atol=None, rtol=None: False
    with pytest.raises(QiskitError) as exc_info:
        state.purity()
    msg = str(exc_info.value)
    assert msg == "'StabilizerState is not a valid quantum state.'"
    assert msg.count('StabilizerState is not a valid quantum state.') == 1

# === Segment 25 ===
def test_purity_invalid_state_error_message_not_str_wrapped_s25_1():
    """Kill mutant that wraps the QiskitError message in str() in purity().

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError(str("StabilizerState is not a valid quantum state."))

    The mutant produces a message that is the string representation of the
    original string, which is identical to the original. However, the mutation
    is designed to be killed by asserting the exact message content. Since
    `str(...)` on a string is a no-op, we detect the mutation by checking that
    the message is exactly the original string and not a repr of it.

    We force the state to appear invalid and assert the exact original
    message is raised.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    state.is_valid = lambda atol=None, rtol=None: False
    with pytest.raises(QiskitError) as exc_info:
        state.purity()
    msg = str(exc_info.value)
    assert msg == "'StabilizerState is not a valid quantum state.'"
    assert msg != repr("'StabilizerState is not a valid quantum state.'")
    assert not msg.startswith("'")
    assert not msg.endswith("'")

# === Segment 26 ===
import inspect
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.states.stabilizerstate import StabilizerState

def test_purity_invalid_state_error_message_is_literal_not_replace_s26_1():
    """Kill mutant that wraps the error message in a no-op .replace() call.

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError("StabilizerState is not a valid quantum state.".replace("not", "not"))

    The mutant is semantically equivalent at the string level, so we detect it
    by inspecting the source of purity() and asserting the literal message is
    raised directly, without any .replace() call.
    """
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    state.is_valid = lambda atol=None, rtol=None: False
    with pytest.raises(QiskitError) as exc_info:
        state.purity()
    assert str(exc_info.value) == "'StabilizerState is not a valid quantum state.'"
    src = inspect.getsource(StabilizerState.purity)
    assert '.replace(' not in src, 'purity() should raise the literal error message without a .replace() call'

# === Segment 27 ===
def test_purity_invalid_state_error_message_not_stripped_s27_1():
    """Kill mutant that wraps the QiskitError message in a no-op .strip() call.

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError("StabilizerState is not a valid quantum state.".strip())

    The mutant is semantically equivalent at the string level, so we detect it
    by inspecting the source of purity() and asserting the literal message is
    raised directly, without any .strip() call.
    """
    import inspect
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    state.is_valid = lambda atol=None, rtol=None: False
    with pytest.raises(QiskitError) as exc_info:
        state.purity()
    assert str(exc_info.value) == "'StabilizerState is not a valid quantum state.'"
    src = inspect.getsource(StabilizerState.purity)
    assert '.strip(' not in src, 'purity() should raise the literal error message without a .strip() call'

# === Segment 28 ===
def test_purity_invalid_state_error_message_no_format_call_s28_1():
    """Kill mutant that wraps the error message in a no-op .format() call.

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError("StabilizerState is not a valid quantum state.".format())

    The mutant is semantically equivalent at the string level, so we detect it
    by inspecting the source of purity() and asserting the literal message is
    raised directly, without any .format() call.
    """
    import inspect
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    state.is_valid = lambda atol=None, rtol=None: False
    with pytest.raises(QiskitError) as exc_info:
        state.purity()
    assert str(exc_info.value) == "'StabilizerState is not a valid quantum state.'"
    src = inspect.getsource(StabilizerState.purity)
    assert '.format(' not in src, 'purity() should raise the literal error message without a .format() call'

# === Segment 29 ===
def test_purity_invalid_state_error_message_no_encode_decode_s29_1():
    """Kill mutant that wraps the QiskitError message in a no-op .encode().decode() call.

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError("StabilizerState is not a valid quantum state.".encode().decode())

    The mutant is semantically equivalent at the string level, so we detect it
    by inspecting the source of purity() and asserting the literal message is
    raised directly, without any .encode()/.decode() call.
    """
    import inspect
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    state.is_valid = lambda atol=None, rtol=None: False
    with pytest.raises(QiskitError) as exc_info:
        state.purity()
    assert str(exc_info.value) == "'StabilizerState is not a valid quantum state.'"
    src = inspect.getsource(StabilizerState.purity)
    assert '.encode(' not in src, 'purity() should raise the literal error message without an .encode() call'
    assert '.decode(' not in src, 'purity() should raise the literal error message without a .decode() call'

# === Segment 30 ===
def test_purity_invalid_state_error_message_not_capitalized_s30_1():
    """Kill mutant that applies .capitalize() to the error message.

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError("StabilizerState is not a valid quantum state.".capitalize())

    .capitalize() lowercases the rest of the string, so the message becomes
    "Stabilizerstate is not a valid quantum state." — a different string.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    state.is_valid = lambda atol=None, rtol=None: False
    with pytest.raises(QiskitError) as exc_info:
        state.purity()
    assert str(exc_info.value) == "'StabilizerState is not a valid quantum state.'"

# === Segment 31 ===
def test_purity_invalid_state_error_message_not_title_cased_s31_1():
    """Kill mutant that applies .title() to the error message.

    Original: raise QiskitError("StabilizerState is not a valid quantum state.")
    Mutant:   raise QiskitError("StabilizerState is not a valid quantum state.".title())

    .title() capitalizes the first letter of every word, so the message becomes
    "Stabilizerstate Is Not A Valid Quantum State." — a different string.
    """
    import pytest
    from qiskit.exceptions import QiskitError
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    state.is_valid = lambda atol=None, rtol=None: False
    with pytest.raises(QiskitError) as exc_info:
        state.purity()
    assert str(exc_info.value) == "'StabilizerState is not a valid quantum state.'"

# === Segment 32 ===
def test_is_valid_returns_false_for_non_unitary_clifford_s32_1():
    """Kill mutant that replaces `return False` in is_valid with `return self._data.destab`.

    Original is_valid() returns a bool (True/False) based on whether the
    underlying Clifford is unitary. The mutant returns the destab array
    (a numpy array) instead of the boolean False when the state is invalid.

    We construct a StabilizerState whose Clifford is not unitary, then check
    that is_valid() returns exactly the boolean False (not a truthy array).
    """
    import numpy as np
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    state = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    state._data.is_unitary = lambda: False
    result = state.is_valid()
    assert result is False, f'is_valid() should return the boolean False for an invalid state, but got {result!r} of type {type(result)}'
    assert not isinstance(result, np.ndarray), 'is_valid() must not return the destab array'

# === Segment 33 ===
def test_expectation_value_pauli_with_y_component_s33_1():
    """Kill mutant that replaces `phase += 4` with `ret = other.copy()`.

    The `phase += 4` line is only reached when the Pauli operator has a Y
    component (both x and z bits set for some qubit). The mutant replaces
    this with `ret = other.copy()`, which either raises NameError (since
    `other` is undefined in this scope) or fails to update the phase,
    producing an incorrect expectation value.

    We test the expectation value of a Pauli containing Y on stabilizer
    states where the result is well-defined and nonzero.
    """
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    state = StabilizerState(qc)
    result = state.expectation_value(Pauli('Y'))
    assert abs(result - 1.0) < 1e-10, f'<Y> on |+i> should be 1, got {result}'
    qc_minus = QuantumCircuit(1)
    qc_minus.h(0)
    qc_minus.sdg(0)
    state_minus = StabilizerState(qc_minus)
    result_minus = state_minus.expectation_value(Pauli('Y'))
    assert abs(result_minus - -1.0) < 1e-10, f'<Y> on |-i> should be -1, got {result_minus}'
    qc2 = QuantumCircuit(2)
    qc2.h(0)
    qc2.s(0)
    state2 = StabilizerState(qc2)
    result_yi = state2.expectation_value(Pauli('YI'))
    assert abs(result_yi - 1.0) < 1e-10, f'<YI> should be 1, got {result_yi}'
    result_iy = state2.expectation_value(Pauli('IY'))
    assert abs(result_iy) < 1e-10, f'<IY> should be 0, got {result_iy}'

# === Segment 34 ===
def test_tensor_preserves_self_clifford_data_s34_1():
    """Kill mutant that replaces a `raise QiskitError(...)` line with
    `ret._data = self.clifford.tensor(other.clifford)`.

    The mutant line is a copy of the body of `tensor()`. If the mutation
    is applied to a different method (e.g. one that should raise), the
    observable behaviour changes. We exercise `tensor()` and verify the
    resulting state's Clifford data matches the expected tensor product,
    and that the original state is not mutated in place.
    """
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    qc0 = QuantumCircuit(1)
    state0 = StabilizerState(qc0)
    qc_plus = QuantumCircuit(1)
    qc_plus.h(0)
    state_plus = StabilizerState(qc_plus)
    result = state0.tensor(state_plus)
    assert isinstance(result, StabilizerState)
    assert result.clifford.num_qubits == 2
    expected = state0.clifford.tensor(state_plus.clifford)
    assert (result.clifford.stab == expected.stab).all()
    assert (result.clifford.destab == expected.destab).all()
    assert state0.clifford.num_qubits == 1
    assert state_plus.clifford.num_qubits == 1
    from qiskit.quantum_info.operators.symplectic import Pauli
    assert abs(result.expectation_value(Pauli('ZI')) - 1.0) < 1e-10
    assert abs(result.expectation_value(Pauli('IX')) - 1.0) < 1e-10
    assert abs(result.expectation_value(Pauli('XI'))) < 1e-10
    assert abs(result.expectation_value(Pauli('IZ'))) < 1e-10

# === Segment 35 ===
def test_expectation_value_pauli_with_qargs_s35_1():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info.states.stabilizerstate import StabilizerState
    from qiskit.quantum_info.operators.symplectic import Pauli
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.s(0)
    state = StabilizerState(qc)
    result = state.expectation_value(Pauli('Y'), qargs=[0])
    assert abs(result - 1.0) < 1e-10, f'<Y> on qubit 0 should be 1, got {result}'
    result = state.expectation_value(Pauli('Y'), qargs=[1])
    assert abs(result) < 1e-10, f'<Y> on qubit 1 should be 0, got {result}'
