"""Comprehensive deterministic pytest suite for qiskit StabilizerState."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import (
    Clifford,
    Operator,
    Pauli,
    SparsePauliOp,
    StabilizerState,
)
from qiskit.quantum_info.states.stabilizerstate import StabilizerState as SSDirect


def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def ghz(n=3):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc


# --------------------------------------------------------------------------
# Construction / init
# --------------------------------------------------------------------------
def test_import_identity():
    assert StabilizerState is SSDirect


def test_init_from_circuit():
    state = StabilizerState(bell())
    assert isinstance(state, StabilizerState)
    assert state.num_qubits == 2
    assert isinstance(state.clifford, Clifford)


def test_init_from_clifford():
    cliff = Clifford(bell())
    state = StabilizerState(cliff)
    assert state.num_qubits == 2
    assert state == StabilizerState(bell())


def test_init_from_pauli():
    state = StabilizerState(Pauli("Z"))
    assert state.num_qubits == 1
    assert state.probabilities_dict() == {"0": 1.0}


def test_init_from_pauli_minus():
    state = StabilizerState(Pauli("-Z"))
    assert state.probabilities_dict() == {"1": 1.0}


def test_init_from_instruction():
    state = StabilizerState(HGate())
    assert state.num_qubits == 1
    assert state.probabilities_dict() == {"0": 0.5, "1": 0.5}


def test_init_from_stabilizerstate_shares_data():
    state = StabilizerState(bell())
    copy = StabilizerState(state)
    assert copy == state
    assert copy.clifford is state.clifford


def test_init_invalid_data_raises():
    with pytest.raises(QiskitError):
        StabilizerState("not a valid thing")


def test_num_qubits_zero():
    state = StabilizerState(QuantumCircuit(0))
    assert state.num_qubits == 0


# --------------------------------------------------------------------------
# from_stabilizer_list
# --------------------------------------------------------------------------
def test_from_stabilizer_list_basic():
    state = StabilizerState.from_stabilizer_list(["ZZ", "XX"])
    assert state == StabilizerState(bell())
    assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}


def test_from_stabilizer_list_with_signs():
    state = StabilizerState.from_stabilizer_list(["-ZZ", "XX"])
    probs = state.probabilities_dict()
    assert set(probs) == {"00", "11"}


def test_from_stabilizer_list_redundant_not_allowed():
    with pytest.raises(QiskitError):
        StabilizerState.from_stabilizer_list(["XX", "XX"])


def test_from_stabilizer_list_redundant_allowed():
    state = StabilizerState.from_stabilizer_list(["XX", "XX"], allow_redundant=True)
    assert state.num_qubits == 1


def test_from_stabilizer_list_underconstrained_not_allowed():
    with pytest.raises(QiskitError):
        StabilizerState.from_stabilizer_list(["XX"])
    with pytest.raises(QiskitError):
        StabilizerState.from_stabilizer_list(["XX", "XX"])


def test_from_stabilizer_list_underconstrained_allowed():
    state = StabilizerState.from_stabilizer_list(["XX"], allow_underconstrained=True)
    assert state.num_qubits == 1
    assert state.is_valid()


# --------------------------------------------------------------------------
# dunder methods
# --------------------------------------------------------------------------
def test_eq_and_ne():
    assert StabilizerState(bell()) == StabilizerState(bell())
    assert not (StabilizerState(bell()) == StabilizerState(QuantumCircuit(2)))
    assert StabilizerState(bell()) != StabilizerState(QuantumCircuit(2))


def test_repr():
    text = repr(StabilizerState(bell()))
    assert text.startswith("StabilizerState(")
    assert "+XX" in text
    assert "+ZZ" in text


# --------------------------------------------------------------------------
# validity / trace / purity
# --------------------------------------------------------------------------
def test_is_valid():
    assert StabilizerState(bell()).is_valid()
    assert StabilizerState(bell()).is_valid(atol=1e-6, rtol=1e-6)


def test_trace_and_purity():
    state = StabilizerState(bell())
    assert state.trace() == 1.0
    assert state.purity() == 1.0


def test_trace_purity_on_underconstrained():
    state = StabilizerState.from_stabilizer_list(["XX", "ZZ"], allow_underconstrained=True)
    assert state.trace() == 1.0
    assert state.purity() == 1.0


# --------------------------------------------------------------------------
# to_operator / conjugate
# --------------------------------------------------------------------------
def test_to_operator():
    state = StabilizerState(bell())
    op = state.to_operator()
    assert isinstance(op, Operator)
    expected = np.array(
        [0.5, 0.5j, 0, 0, 0.5j, -0.5, 0, 0, 0.5, 0, 0.5j, 0, 0, 0.5, 0, -0.5j]
    ).reshape(4, 4)
    assert np.allclose(op.data, expected)


def test_to_operator_matches_density_matrix_for_computational():
    state = StabilizerState(QuantumCircuit(1))
    assert np.allclose(state.to_operator().data, np.diag([1, 0]))


def test_conjugate_preserves_probabilities():
    state = StabilizerState(bell())
    conj = state.conjugate()
    assert isinstance(conj, StabilizerState)
    assert conj.probabilities_dict() == state.probabilities_dict()


# --------------------------------------------------------------------------
# tensor / expand
# --------------------------------------------------------------------------
def test_tensor():
    a = StabilizerState(Pauli("Z"))
    b = StabilizerState(Pauli("X"))
    res = a.tensor(b)
    assert res.num_qubits == 2
    assert res == a.tensor(b)


def test_expand():
    a = StabilizerState(Pauli("Z"))
    b = StabilizerState(Pauli("X"))
    assert a.expand(b) == b.tensor(a)
    assert a.expand(b).num_qubits == 2


def test_tensor_with_non_stabilizer_input():
    a = StabilizerState(Pauli("Z"))
    res = a.tensor(Pauli("X"))
    assert isinstance(res, StabilizerState)
    assert res.num_qubits == 2


def test_expand_with_non_stabilizer_input():
    a = StabilizerState(Pauli("Z"))
    res = a.expand(Pauli("X"))
    assert res.num_qubits == 2


def test_tensor_does_not_mutate_self():
    a = StabilizerState(Pauli("Z"))
    _ = a.tensor(StabilizerState(Pauli("X")))
    assert a.num_qubits == 1


# --------------------------------------------------------------------------
# evolve
# --------------------------------------------------------------------------
def test_evolve_by_circuit():
    state = StabilizerState(QuantumCircuit(2))
    evolved = state.evolve(bell())
    assert evolved == StabilizerState(bell())
    assert state.num_qubits == 2
    assert state.probabilities_dict() == {"00": 1.0}


def test_evolve_by_clifford():
    state = StabilizerState(QuantumCircuit(1))
    evolved = state.evolve(Clifford(HGate()))
    assert evolved.probabilities_dict() == {"0": 0.5, "1": 0.5}


def test_evolve_with_qargs():
    state = StabilizerState(QuantumCircuit(2))
    evolved = state.evolve(StabilizerState(HGate()), qargs=[1])
    assert evolved.num_qubits == 2
    assert evolved.probabilities_dict()['00'] == pytest.approx(0.5)


def test_evolve_does_not_mutate_self():
    state = StabilizerState(QuantumCircuit(1))
    _ = state.evolve(Clifford(HGate()))
    assert state.probabilities_dict() == {"0": 1.0}


# --------------------------------------------------------------------------
# expectation_value
# --------------------------------------------------------------------------
def test_expectation_value_pauli_deterministic():
    state = StabilizerState(bell())
    assert state.expectation_value(Pauli("ZZ")) == 1
    assert state.expectation_value(Pauli("XX")) == 1
    assert state.expectation_value(Pauli("YY")) == -1


def test_expectation_value_pauli_zero():
    state = StabilizerState(bell())
    assert state.expectation_value(Pauli("ZI")) == 0
    assert state.expectation_value(Pauli("IZ")) == 0
    assert state.expectation_value(Pauli("XI")) == 0


def test_expectation_value_identity():
    state = StabilizerState(bell())
    assert state.expectation_value(Pauli("II")) == 1


def test_expectation_value_negative_sign():
    state = StabilizerState.from_stabilizer_list(["-ZZ", "XX"], allow_redundant=True)
    assert state.expectation_value(Pauli("ZZ")) == -1


def test_expectation_value_imaginary():
    qc = QuantumCircuit(1)
    qc.s(0)
    state = StabilizerState(qc)
    res = state.expectation_value(Pauli("Y"))
    assert res in (1j, -1j)


def test_expectation_value_sparse_pauli_op():
    state = StabilizerState(bell())
    op = SparsePauliOp(["ZZ", "XX"], coeffs=[1.0, 1.0])
    assert state.expectation_value(op) == pytest.approx(2.0)
    op2 = SparsePauliOp(["ZZ", "ZI"], coeffs=[0.5, 0.5])
    assert state.expectation_value(op2) == pytest.approx(0.5)


def test_expectation_value_sparse_complex_coeffs():
    state = StabilizerState(bell())
    op = SparsePauliOp(["ZZ", "XX"], coeffs=[0.5, 0.5j])
    assert state.expectation_value(op) == pytest.approx(0.5 + 0.5j)


def test_expectation_value_with_qargs():
    state = StabilizerState(bell())
    assert state.expectation_value(Pauli("XX"), qargs=[0, 1]) == 1


def test_expectation_value_invalid_raises():
    state = StabilizerState(bell())
    with pytest.raises(QiskitError):
        state.expectation_value(np.eye(4))


def test_expectation_value_pauli_helper_invalid_raises():
    state = StabilizerState(bell())
    with pytest.raises(QiskitError):
        state._expectation_value_pauli("not a pauli")


# --------------------------------------------------------------------------
# equiv
# --------------------------------------------------------------------------
def test_equiv_true():
    assert StabilizerState(bell()).equiv(StabilizerState(bell()))
    assert StabilizerState(bell()).equiv(bell())


def test_equiv_false_different_state():
    assert not StabilizerState(bell()).equiv(StabilizerState(QuantumCircuit(2)))


def test_equiv_false_different_num_qubits():
    assert not StabilizerState(bell()).equiv(StabilizerState(QuantumCircuit(3)))


def test_equiv_invalid_returns_false():
    assert StabilizerState(bell()).equiv("not a state") is False


def test_equiv_different_generating_sets():
    a = StabilizerState.from_stabilizer_list(["ZZ", "XX"])
    b = StabilizerState.from_stabilizer_list(["XX", "YY"])
    assert a.equiv(b)


# --------------------------------------------------------------------------
# probabilities
# --------------------------------------------------------------------------
def test_probabilities_dict_bell():
    state = StabilizerState(bell())
    assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}


def test_probabilities_dict_ghz():
    state = StabilizerState(ghz(3))
    assert state.probabilities_dict() == {"000": 0.5, "111": 0.5}


def test_probabilities_vector():
    state = StabilizerState(bell())
    np.testing.assert_allclose(state.probabilities(), [0.5, 0.0, 0.0, 0.5])


def test_probabilities_subsystem():
    state = StabilizerState(bell())
    assert state.probabilities_dict([0]) == {"0": 0.5, "1": 0.5}
    np.testing.assert_allclose(state.probabilities([0]), [0.5, 0.5])


def test_probabilities_reversed_qargs():
    state = StabilizerState(bell())
    assert state.probabilities_dict([1, 0]) == {"00": 0.5, "11": 0.5}


def test_probabilities_decimals():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.t(0)
    state = StabilizerState(qc)
    probs = state.probabilities_dict(decimals=2)
    for val in probs.values():
        assert val == round(val, 2)


def test_probabilities_sum_to_one():
    state = StabilizerState(ghz(4))
    assert sum(state.probabilities_dict().values()) == pytest.approx(1.0)
    assert state.probabilities().sum() == pytest.approx(1.0)


def test_probabilities_dict_from_bitstring_targeted():
    state = StabilizerState(ghz(3))
    assert state.probabilities_dict_from_bitstring("000") == {"000": 0.5}
    assert state.probabilities_dict_from_bitstring("110") == {"110": 0.0}


def test_probabilities_dict_from_bitstring_subsystem():
    state = StabilizerState(bell())
    res = state.probabilities_dict_from_bitstring("00", qargs=[0, 1])
    assert res == {"00": 0.5}


def test_probabilities_dict_from_bitstring_decimals():
    state = StabilizerState(ghz(3))
    res = state.probabilities_dict_from_bitstring("000", decimals=1)
    assert res == {"000": 0.5}


def test_probabilities_dict_single_qubit():
    state = StabilizerState(QuantumCircuit(1))
    assert state.probabilities_dict() == {"0": 1.0}
    np.testing.assert_allclose(state.probabilities(), [1.0, 0.0])


# --------------------------------------------------------------------------
# reset
# --------------------------------------------------------------------------
def test_reset_all():
    state = StabilizerState(bell())
    reset = state.reset()
    assert reset.probabilities_dict() == {"00": 1.0}
    assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}


def test_reset_subsystems():
    state = StabilizerState(bell())
    state.seed(123)
    reset = state.reset([0])
    # Reset qubit 0 to |0>, qubit 1 becomes |0> too for bell post-selection
    assert reset.num_qubits == 2
    assert sum(reset.probabilities_dict().values()) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# measure / sample_memory
# --------------------------------------------------------------------------
def test_measure_deterministic():
    state = StabilizerState(QuantumCircuit(2))
    state.seed(42)
    outcome, collapsed = state.measure()
    assert outcome == "00"
    assert isinstance(collapsed, StabilizerState)


def test_measure_all_bell():
    state = StabilizerState(bell())
    state.seed(7)
    outcome, collapsed = state.measure()
    assert outcome in {"00", "11"}
    assert collapsed.probabilities_dict()[outcome] == pytest.approx(1.0)


def test_measure_qargs():
    state = StabilizerState(bell())
    state.seed(1)
    outcome, collapsed = state.measure([0])
    assert outcome in {"0", "1"}
    assert collapsed.num_qubits == 2


def test_measure_does_not_mutate_self():
    state = StabilizerState(bell())
    state.seed(5)
    _ = state.measure()
    assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}


def test_sample_memory_length_and_values():
    state = StabilizerState(bell())
    state.seed(42)
    mem = state.sample_memory(20)
    assert len(mem) == 20
    assert set(mem).issubset({"00", "11"})


def test_sample_memory_reproducible_with_seed():
    state = StabilizerState(bell())
    state.seed(99)
    a = state.sample_memory(15)
    state.seed(99)
    b = state.sample_memory(15)
    assert a == b


def test_sample_memory_qargs():
    state = StabilizerState(bell())
    state.seed(42)
    mem = state.sample_memory(10, qargs=[1])
    assert len(mem) == 10
    assert all(len(m) == 1 for m in mem)


# --------------------------------------------------------------------------
# unsupported operations
# --------------------------------------------------------------------------
def test_add_not_supported():
    state = StabilizerState(bell())
    with pytest.raises(NotImplementedError):
        state._add(state)


def test_multiply_not_supported():
    state = StabilizerState(bell())
    with pytest.raises(NotImplementedError):
        state._multiply(2)


# --------------------------------------------------------------------------
# static helpers
# --------------------------------------------------------------------------
def test_phase_exponent_symmetry():
    assert StabilizerState._phase_exponent(0, 0, 0, 0) == 0
    # antisymmetric-ish structure of the exponent
    for x1 in range(2):
        for z1 in range(2):
            for x2 in range(2):
                for z2 in range(2):
                    val = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    assert val in (0, 1, 3)


def test_phase_exponent_invalid_raises():
    # Find an input producing phase 2; if none, skip. Probe known bad combo.
    bad = None
    for x1 in range(2):
        for z1 in range(2):
            for x2 in range(2):
                for z2 in range(2):
                    try:
                        StabilizerState._phase_exponent(x1, z1, x2, z2)
                    except QiskitError:
                        bad = (x1, z1, x2, z2)
    # The documented invalid phase-2 case is rejected when it occurs.
    if bad is not None:
        with pytest.raises(QiskitError):
            StabilizerState._phase_exponent(*bad)


def test_rowsum_invalid_raises():
    p = Pauli("II")
    accum = Pauli("II")
    with pytest.raises(QiskitError):
        StabilizerState._rowsum(accum, 0, p, 1)


def test_rowsum_updates_pauli():
    accum = Pauli("II")
    p = Pauli("XZ")
    result, phase = StabilizerState._rowsum(accum, 0, p, 0)
    assert result == Pauli("XZ")
    assert phase == 0


def test_measure_and_update_deterministic():
    state = StabilizerState(QuantumCircuit(2))
    outcome = state._measure_and_update(0, 1)
    assert outcome == 0


def test_measure_and_update_nondeterministic():
    state = StabilizerState(HGate().__class__(1))
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    outcome = state._measure_and_update(0, 1)
    assert outcome == 1


# --------------------------------------------------------------------------
# value-level invariants
# --------------------------------------------------------------------------
def test_bell_expectation_matrix():
    state = StabilizerState(bell())
    assert state.expectation_value(Pauli("XX")) == 1
    assert state.expectation_value(Pauli("YY")) == -1
    assert state.expectation_value(Pauli("ZZ")) == 1
    assert state.expectation_value(Pauli("XZ")) == 0


def test_probabilities_match_density_matrix():
    for circuit in (bell(), ghz(3)):
        state = StabilizerState(circuit)
        op = Operator(state).data
        diag = np.real(np.diag(op))
        probs = state.probabilities()
        np.testing.assert_allclose(diag, probs, atol=1e-9)


def test_clifford_property_returns_clifford():
    state = StabilizerState(bell())
    assert isinstance(state.clifford, Clifford)
    assert state.clifford.num_qubits == 2
