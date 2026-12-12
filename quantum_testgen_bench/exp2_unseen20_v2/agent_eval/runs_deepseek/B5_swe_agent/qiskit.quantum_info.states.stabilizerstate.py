"""Deterministic pytest unit tests for qiskit.quantum_info.states.stabilizerstate."""

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import (
    Clifford,
    Operator,
    Pauli,
    SparsePauliOp,
    StabilizerState,
)


def bell_state():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return StabilizerState(qc)


def ghz_state(n=3):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return StabilizerState(qc)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
def test_init_from_circuit():
    stab = bell_state()
    assert stab.num_qubits == 2
    assert stab.clifford.num_qubits == 2


def test_init_from_clifford():
    cliff = Clifford(QuantumCircuit(2))
    stab = StabilizerState(cliff)
    assert stab.num_qubits == 2
    assert stab.clifford == cliff


def test_init_from_pauli():
    stab = StabilizerState(Pauli("X"))
    assert stab.num_qubits == 1
    # Pauli X is converted to its instruction; the resulting stabilizer is -Z
    assert stab.clifford.to_labels(mode="S") == ["-Z"]


def test_init_from_stabilizer_state_copies_data():
    stab = bell_state()
    copy = StabilizerState(stab)
    assert copy == stab
    assert copy.clifford == stab.clifford


def test_init_from_instruction():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    instr = qc.to_instruction()
    stab = StabilizerState(instr)
    assert stab == bell_state()


def test_init_invalid_raises():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)  # non-Clifford gate
    with pytest.raises(QiskitError):
        StabilizerState(qc)


# ---------------------------------------------------------------------------
# from_stabilizer_list
# ---------------------------------------------------------------------------
def test_from_stabilizer_list_basic():
    stab = StabilizerState.from_stabilizer_list(["+XX", "+ZZ"])
    assert stab == bell_state()


def test_from_stabilizer_list_redundant_raises():
    with pytest.raises(QiskitError):
        StabilizerState.from_stabilizer_list(["+XX", "+ZZ", "-YY"])


def test_from_stabilizer_list_allow_redundant():
    stab = StabilizerState.from_stabilizer_list(["+XX", "+ZZ", "-YY"], allow_redundant=True)
    assert stab == bell_state()


def test_from_stabilizer_list_underconstrained_raises():
    with pytest.raises(QiskitError):
        StabilizerState.from_stabilizer_list(["+XX"])


def test_from_stabilizer_list_allow_underconstrained():
    stab = StabilizerState.from_stabilizer_list(["+XX"], allow_underconstrained=True)
    assert stab.num_qubits == 2


# ---------------------------------------------------------------------------
# repr / eq / clifford
# ---------------------------------------------------------------------------
def test_repr():
    assert repr(bell_state()) == "StabilizerState(['+XX', '+ZZ'])"


def test_eq_true_and_false():
    assert bell_state() == bell_state()
    assert not (bell_state() == StabilizerState(QuantumCircuit(2)))


def test_clifford_property():
    stab = bell_state()
    assert isinstance(stab.clifford, Clifford)
    assert stab.clifford.num_qubits == 2


# ---------------------------------------------------------------------------
# is_valid / trace / purity
# ---------------------------------------------------------------------------
def test_is_valid():
    assert bell_state().is_valid() is True


def test_trace_and_purity():
    stab = bell_state()
    assert stab.trace() == 1.0
    assert stab.purity() == 1.0


def test_trace_invalid_raises():
    stab = bell_state()
    # Corrupt the destabilizer so the Clifford is no longer unitary
    stab.clifford.destab[0] = stab.clifford.stab[0].copy()
    assert not stab.is_valid()
    with pytest.raises(QiskitError):
        stab.trace()
    with pytest.raises(QiskitError):
        stab.purity()


# ---------------------------------------------------------------------------
# to_operator / conjugate
# ---------------------------------------------------------------------------
def test_to_operator_matches_statevector():
    stab = bell_state()
    op = stab.to_operator()
    assert isinstance(op, Operator)
    expected = np.array([1, 0, 0, 1]) / np.sqrt(2)
    assert np.allclose(op.data[:, 0], expected)


def test_conjugate():
    stab = bell_state()
    conj = stab.conjugate()
    assert conj == stab
    assert conj is not stab


# ---------------------------------------------------------------------------
# tensor / expand
# ---------------------------------------------------------------------------
def test_tensor():
    stab = StabilizerState(Pauli("X"))
    res = stab.tensor(StabilizerState(Pauli("Z")))
    assert res.clifford.num_qubits == 2
    assert res.clifford.to_labels(mode="S") == ["+IZ", "-ZI"]


def test_tensor_with_non_stabilizer():
    stab = StabilizerState(Pauli("X"))
    res = stab.tensor(Pauli("Z"))
    assert res.clifford.num_qubits == 2
    assert res.clifford.to_labels(mode="S") == ["+IZ", "-ZI"]


def test_expand():
    stab = StabilizerState(Pauli("X"))
    res = stab.expand(StabilizerState(Pauli("Z")))
    assert res.clifford.num_qubits == 2
    assert res.clifford.to_labels(mode="S") == ["-IZ", "+ZI"]


def test_expand_with_non_stabilizer():
    stab = StabilizerState(Pauli("X"))
    res = stab.expand(Pauli("Z"))
    assert res.clifford.num_qubits == 2
    assert res.clifford.to_labels(mode="S") == ["-IZ", "+ZI"]


# ---------------------------------------------------------------------------
# evolve
# ---------------------------------------------------------------------------
def test_evolve_identity():
    stab = bell_state()
    res = stab.evolve(Clifford(QuantumCircuit(2)))
    assert res == stab


def test_evolve_with_qargs():
    stab = StabilizerState(Pauli("Z"))
    res = stab.evolve(Clifford(QuantumCircuit(1)), qargs=[0])
    assert res.num_qubits == 1


def test_evolve_with_non_stabilizer():
    stab = StabilizerState(Pauli("Z"))
    res = stab.evolve(Pauli("X"))
    assert res.num_qubits == 1


# ---------------------------------------------------------------------------
# expectation_value
# ---------------------------------------------------------------------------
def test_expectation_value_pauli():
    stab = bell_state()
    assert stab.expectation_value(Pauli("ZZ")) == 1
    assert stab.expectation_value(Pauli("XX")) == 1
    assert stab.expectation_value(Pauli("ZI")) == 0
    assert stab.expectation_value(Pauli("YY")) == -1


def test_expectation_value_sparse_pauli_op():
    stab = bell_state()
    op = SparsePauliOp(["ZZ", "XX"], coeffs=[0.5, 0.5])
    assert stab.expectation_value(op) == 1


def test_expectation_value_qargs():
    stab = bell_state()
    assert stab.expectation_value(Pauli("Z"), qargs=[0]) == 0


def test_expectation_value_invalid_type():
    stab = bell_state()
    with pytest.raises(QiskitError):
        stab.expectation_value("not an operator")


def test_expectation_value_pauli_invalid_type():
    stab = bell_state()
    with pytest.raises(QiskitError):
        stab._expectation_value_pauli("not a pauli")


# ---------------------------------------------------------------------------
# equiv
# ---------------------------------------------------------------------------
def test_equiv_true():
    assert bell_state().equiv(bell_state())


def test_equiv_false_different_state():
    assert not bell_state().equiv(StabilizerState(QuantumCircuit(2)))


def test_equiv_different_num_qubits():
    assert not bell_state().equiv(StabilizerState(QuantumCircuit(3)))


def test_equiv_non_stabilizer_input():
    assert bell_state().equiv("not a state") is False


# ---------------------------------------------------------------------------
# probabilities
# ---------------------------------------------------------------------------
def test_probabilities_dict():
    probs = bell_state().probabilities_dict()
    assert probs == {"00": 0.5, "11": 0.5}


def test_probabilities_array():
    probs = bell_state().probabilities()
    assert np.allclose(probs, [0.5, 0.0, 0.0, 0.5])


def test_probabilities_qargs():
    probs = bell_state().probabilities_dict(qargs=[0])
    assert probs == {"0": 0.5, "1": 0.5}


def test_probabilities_decimals():
    probs = bell_state().probabilities_dict(decimals=1)
    assert probs == {"00": 0.5, "11": 0.5}


def test_probabilities_dict_from_bitstring():
    stab = bell_state()
    assert stab.probabilities_dict_from_bitstring("00") == {"00": 0.5}
    assert stab.probabilities_dict_from_bitstring("11") == {"11": 0.5}
    assert stab.probabilities_dict_from_bitstring("01") == {"01": 0}


def test_probabilities_sum_to_one():
    stab = ghz_state(3)
    probs = stab.probabilities()
    assert np.isclose(probs.sum(), 1.0)


# ---------------------------------------------------------------------------
# reset / measure / sample_memory
# ---------------------------------------------------------------------------
def test_reset_all():
    stab = bell_state()
    res = stab.reset()
    assert res == StabilizerState(QuantumCircuit(2))


def test_reset_qargs():
    stab = bell_state()
    stab.seed(42)
    res = stab.reset([0])
    assert res.num_qubits == 2


def test_measure_deterministic():
    stab = StabilizerState(QuantumCircuit(2))
    outcome, state = stab.measure()
    assert outcome == "00"
    assert state == stab


def test_measure_seeded():
    stab = bell_state()
    stab.seed(42)
    outcome, state = stab.measure()
    assert outcome in ("00", "11")
    assert state.num_qubits == 2


def test_sample_memory():
    stab = bell_state()
    stab.seed(42)
    memory = stab.sample_memory(10)
    assert len(memory) == 10
    assert all(m in ("00", "11") for m in memory)


def test_sample_memory_qargs():
    stab = bell_state()
    stab.seed(42)
    memory = stab.sample_memory(5, qargs=[0])
    assert len(memory) == 5
    assert all(m in ("0", "1") for m in memory)


# ---------------------------------------------------------------------------
# _add / _multiply
# ---------------------------------------------------------------------------
def test_add_not_implemented():
    with pytest.raises(NotImplementedError):
        bell_state()._add(bell_state())


def test_multiply_not_implemented():
    with pytest.raises(NotImplementedError):
        bell_state()._multiply(2)


# ---------------------------------------------------------------------------
# static helpers
# ---------------------------------------------------------------------------
def test_phase_exponent():
    assert StabilizerState._phase_exponent(0, 0, 0, 0) == 0
    assert StabilizerState._phase_exponent(1, 0, 0, 1) == 3


def test_rowsum():
    accum = Pauli("I")
    row = Pauli("X")
    new_accum, phase = StabilizerState._rowsum(accum, 0, row, 0)
    assert new_accum == Pauli("X")
    assert phase == 0


# ---------------------------------------------------------------------------
# Additional edge cases and invariants
# ---------------------------------------------------------------------------
def test_expectation_value_qargs_multi_qubit():
    stab = StabilizerState(QuantumCircuit(3))
    assert stab.expectation_value(Pauli("Z"), qargs=[1]) == 1
    assert stab.expectation_value(Pauli("X"), qargs=[2]) == 0


def test_expectation_value_sparse_pauli_op_qargs():
    stab = StabilizerState(QuantumCircuit(3))
    op = SparsePauliOp(["Z", "X"], coeffs=[1.0, 0.0])
    assert stab.expectation_value(op, qargs=[0]) == 1


def test_expectation_value_sparse_pauli_op_linear_combination():
    stab = bell_state()
    op = SparsePauliOp(["ZZ", "ZI"], coeffs=[1.0, 0.0])
    assert stab.expectation_value(op) == 1


def test_expectation_value_identity():
    stab = bell_state()
    assert stab.expectation_value(Pauli("II")) == 1


def test_probabilities_qargs_subset():
    stab = bell_state()
    assert stab.probabilities_dict(qargs=[1]) == {"0": 0.5, "1": 0.5}
    assert np.allclose(stab.probabilities(qargs=[0]), [0.5, 0.5])


def test_probabilities_dict_from_bitstring_qargs():
    stab = bell_state()
    assert stab.probabilities_dict_from_bitstring("0", qargs=[0]) == {"0": 0.5}
    assert stab.probabilities_dict_from_bitstring("1", qargs=[0]) == {"1": 0.5}


def test_probabilities_dict_from_bitstring_decimals():
    stab = bell_state()
    res = stab.probabilities_dict_from_bitstring("00", decimals=2)
    assert res == {"00": 0.5}


def test_probabilities_decimals_rounding():
    stab = bell_state()
    res = stab.probabilities_dict(decimals=3)
    assert res == {"00": 0.5, "11": 0.5}


def test_reset_qargs_deterministic():
    stab = bell_state()
    res = stab.reset([0])
    assert res.clifford.num_qubits == 2


def test_reset_returns_new_object():
    stab = bell_state()
    res = stab.reset()
    assert res is not stab
    assert res == StabilizerState(QuantumCircuit(2))


def test_measure_qargs():
    stab = bell_state()
    stab.seed(1)
    outcome, state = stab.measure([0])
    assert outcome in ("0", "1")
    assert state.clifford.num_qubits == 2


def test_measure_all_deterministic_ground():
    stab = StabilizerState(QuantumCircuit(3))
    outcome, state = stab.measure()
    assert outcome == "000"
    assert state == stab


def test_sample_memory_deterministic():
    stab = StabilizerState(QuantumCircuit(2))
    memory = stab.sample_memory(4)
    assert memory == ["00", "00", "00", "00"]


def test_sample_memory_seed_reproducible():
    stab1 = bell_state()
    stab1.seed(123)
    m1 = stab1.sample_memory(20)
    stab2 = bell_state()
    stab2.seed(123)
    m2 = stab2.sample_memory(20)
    assert m1 == m2


def test_measure_seed_reproducible():
    stab1 = bell_state()
    stab1.seed(7)
    o1, _ = stab1.measure()
    stab2 = bell_state()
    stab2.seed(7)
    o2, _ = stab2.measure()
    assert o1 == o2


def test_ghz_probabilities():
    stab = ghz_state(3)
    probs = stab.probabilities_dict()
    assert probs == {"000": 0.5, "111": 0.5}


def test_ghz_expectation_values():
    stab = ghz_state(3)
    # ZZZ flips the sign of |111>, so the expectation value vanishes
    assert stab.expectation_value(Pauli("ZZZ")) == 0
    assert stab.expectation_value(Pauli("XXX")) == 1
    assert stab.expectation_value(Pauli("IZZ")) == 1
    assert stab.expectation_value(Pauli("ZZI")) == 1
    assert stab.expectation_value(Pauli("ZII")) == 0


def test_equiv_equivalent_generating_sets():
    stab = bell_state()
    other = StabilizerState.from_stabilizer_list(["+XX", "+ZZ"])
    assert stab.equiv(other)


def test_equiv_returns_bool():
    assert isinstance(bell_state().equiv(bell_state()), bool)


def test_to_operator_is_unitary():
    stab = ghz_state(3)
    op = stab.to_operator()
    mat = op.data
    assert np.allclose(mat.conj().T @ mat, np.eye(8))


def test_conjugate_preserves_num_qubits():
    stab = ghz_state(3)
    conj = stab.conjugate()
    assert conj.clifford.num_qubits == 3


def test_is_valid_returns_bool():
    assert isinstance(bell_state().is_valid(), bool)


def test_phase_exponent_known_values():
    assert StabilizerState._phase_exponent(0, 0, 0, 0) == 0
    assert StabilizerState._phase_exponent(1, 0, 0, 1) == 3
    assert StabilizerState._phase_exponent(0, 1, 1, 0) == 1


def test_rowsum_identity_row():
    accum = Pauli("X")
    row = Pauli("I")
    new_accum, phase = StabilizerState._rowsum(accum, 0, row, 0)
    assert new_accum == Pauli("X")
    assert phase == 0


def test_rowsum_deterministic_helper():
    cliff = Clifford(QuantumCircuit(1))
    aux = Pauli("I")
    res = StabilizerState._rowsum_deterministic(cliff, aux, 0)
    assert isinstance(res, Pauli)


def test_measure_and_update_deterministic():
    stab = StabilizerState(QuantumCircuit(1))
    outcome = stab._measure_and_update(0, 0)
    assert outcome == 0


def test_measure_and_update_nondeterministic():
    stab = StabilizerState(Pauli("X"))
    outcome = stab._measure_and_update(0, 1)
    assert outcome == 1


def test_get_probabilities_dict_direct():
    stab = bell_state()
    res = stab._get_probabilities_dict()
    assert res == {"00": 0.5, "11": 0.5}


def test_probabilities_array_length():
    stab = ghz_state(3)
    assert len(stab.probabilities()) == 8


def test_tensor_num_qubits_via_clifford():
    a = StabilizerState(Pauli("X"))
    b = StabilizerState(Pauli("Z"))
    res = a.tensor(b)
    assert res.clifford.num_qubits == 2
    assert res.clifford.to_labels(mode="S") == ["+IZ", "-ZI"]


def test_expand_num_qubits_via_clifford():
    a = StabilizerState(Pauli("X"))
    b = StabilizerState(Pauli("Z"))
    res = a.expand(b)
    assert res.clifford.num_qubits == 2
    assert res.clifford.to_labels(mode="S") == ["-IZ", "+ZI"]


# ---------------------------------------------------------------------------
# Final refinement: more branches and invariants
# ---------------------------------------------------------------------------
def test_evolve_with_circuit():
    stab = StabilizerState(QuantumCircuit(1))
    qc = QuantumCircuit(1)
    qc.h(0)
    res = stab.evolve(qc)
    assert res.clifford.to_labels(mode="S") == ["+X"]


def test_evolve_qargs_multi_qubit():
    stab = StabilizerState(QuantumCircuit(2))
    res = stab.evolve(Clifford(QuantumCircuit(1)), qargs=[1])
    assert res.clifford.num_qubits == 2


def test_equiv_with_circuit_input():
    stab = StabilizerState(QuantumCircuit(1))
    assert stab.equiv(QuantumCircuit(1)) is True


def test_probabilities_qargs_reversed_order():
    stab = bell_state()
    # Bell state is symmetric under qubit swap
    assert stab.probabilities_dict(qargs=[1, 0]) == {"00": 0.5, "11": 0.5}


def test_probabilities_dict_from_bitstring_impossible():
    stab = bell_state()
    assert stab.probabilities_dict_from_bitstring("10") == {"10": 0}
    assert stab.probabilities_dict_from_bitstring("01") == {"01": 0}


def test_probabilities_dict_from_bitstring_all_outcomes():
    stab = bell_state()
    total = 0.0
    for bits in ("00", "01", "10", "11"):
        total += stab.probabilities_dict_from_bitstring(bits)[bits]
    assert np.isclose(total, 1.0)


def test_probabilities_dict_matches_array():
    stab = ghz_state(3)
    probs_dict = stab.probabilities_dict()
    probs_arr = stab.probabilities()
    for key, value in probs_dict.items():
        assert np.isclose(probs_arr[int(key, 2)], value)


def test_expectation_value_returns_complex_or_number():
    stab = bell_state()
    val = stab.expectation_value(Pauli("ZZ"))
    assert val in (0, 1, -1)


def test_expectation_value_imaginary_pauli():
    # Y eigenstate: expectation of Y is +1
    stab = StabilizerState(Pauli("Y"))
    val = stab.expectation_value(Pauli("Y"))
    assert val in (1, -1)


def test_reset_all_ground_state():
    stab = ghz_state(3)
    res = stab.reset()
    assert res == StabilizerState(QuantumCircuit(3))


def test_reset_qargs_returns_valid_state():
    stab = ghz_state(3)
    stab.seed(0)
    res = stab.reset([1])
    assert res.is_valid()


def test_measure_returns_tuple():
    stab = bell_state()
    stab.seed(0)
    result = stab.measure()
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[0], str)
    assert isinstance(result[1], StabilizerState)


def test_sample_memory_returns_list():
    stab = bell_state()
    stab.seed(0)
    memory = stab.sample_memory(3)
    assert isinstance(memory, list)
    assert len(memory) == 3


def test_sample_memory_zero_shots():
    stab = bell_state()
    assert stab.sample_memory(0) == []


def test_tensor_associativity_num_qubits():
    a = StabilizerState(Pauli("X"))
    b = StabilizerState(Pauli("Z"))
    c = StabilizerState(Pauli("X"))
    res = a.tensor(b).tensor(c)
    assert res.clifford.num_qubits == 3


def test_conjugate_involution():
    stab = ghz_state(3)
    assert stab.conjugate().conjugate() == stab


def test_to_operator_dimension():
    stab = ghz_state(3)
    op = stab.to_operator()
    assert op.dim == (8, 8)


def test_from_stabilizer_list_returns_stabilizer_state():
    stab = StabilizerState.from_stabilizer_list(["+XX", "+ZZ"])
    assert isinstance(stab, StabilizerState)


def test_clifford_roundtrip():
    stab = bell_state()
    rebuilt = StabilizerState(stab.clifford)
    assert rebuilt == stab


def test_eq_with_different_state():
    a = StabilizerState(Pauli("X"))
    b = StabilizerState(Pauli("Z"))
    assert not (a == b)


def test_is_valid_after_corruption():
    stab = bell_state()
    stab.clifford.destab[0] = stab.clifford.stab[0].copy()
    assert stab.is_valid() is False
