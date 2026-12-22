"""Unit tests for qiskit.quantum_info.states.stabilizerstate."""

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, CXGate, SGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import (
    Clifford,
    Operator,
    Pauli,
    SparsePauliOp,
    StabilizerState,
    Statevector,
    random_clifford,
    random_pauli,
)
from qiskit.quantum_info.states.stabilizerstate import StabilizerState as SSFromModule


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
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


def zero_state(n):
    return StabilizerState(QuantumCircuit(n))


# ---------------------------------------------------------------------------
# Module / import sanity
# ---------------------------------------------------------------------------
def test_import_identity():
    assert SSFromModule is StabilizerState


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
def test_init_from_circuit():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    assert state.num_qubits == 2
    assert state.is_valid()
    assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}


def test_init_from_clifford():
    cliff = Clifford(QuantumCircuit(2))
    state = StabilizerState(cliff)
    assert state.num_qubits == 2
    assert state.probabilities_dict() == {"00": 1.0}
    assert state.clifford == cliff


def test_init_from_stabilizer_state_shares_data():
    state = zero_state(2)
    other = StabilizerState(state)
    assert other == state
    assert other._data is state._data


def test_init_from_pauli():
    state = StabilizerState(Pauli("X"))
    assert state.num_qubits == 1
    assert state.probabilities_dict() == {"1": 1.0}
    assert state.expectation_value(Pauli("Z")) == -1

    state = StabilizerState(Pauli("-Z"))
    assert state.probabilities_dict() == {"0": 1.0}
    assert state.expectation_value(Pauli("Z")) == 1


def test_init_from_instruction():
    state = StabilizerState(HGate())
    assert state.num_qubits == 1
    assert state.probabilities_dict() == {"0": 0.5, "1": 0.5}
    assert state.expectation_value(Pauli("X")) == 1

    state = StabilizerState(CXGate())
    assert state.num_qubits == 2
    assert state.probabilities_dict() == {"00": 1.0}


def test_init_non_clifford_circuit_raises():
    qc = QuantumCircuit(1)
    qc.t(0)
    with pytest.raises(QiskitError):
        StabilizerState(qc)


def test_init_invalid_string_raises():
    with pytest.raises(QiskitError):
        StabilizerState("not a valid state")


def test_init_invalid_type_raises():
    with pytest.raises(TypeError):
        StabilizerState(123)


# ---------------------------------------------------------------------------
# from_stabilizer_list
# ---------------------------------------------------------------------------
def test_from_stabilizer_list():
    state = StabilizerState.from_stabilizer_list(["ZXX", "-XYX", "+ZYY"])
    assert state.num_qubits == 3
    assert state.is_valid()
    probs = state.probabilities_dict()
    assert set(probs) == {"010", "110", "001", "101"}
    for value in probs.values():
        assert value == pytest.approx(0.25)


def test_from_stabilizer_list_single_qubit():
    state = StabilizerState.from_stabilizer_list(["Z"])
    assert state.probabilities_dict() == {"0": 1.0}
    state = StabilizerState.from_stabilizer_list(["-Z"])
    assert state.probabilities_dict() == {"1": 1.0}


def test_from_stabilizer_list_redundant_raises():
    with pytest.raises(QiskitError, match="redundant"):
        StabilizerState.from_stabilizer_list(["ZZ", "ZZ"])


def test_from_stabilizer_list_redundant_allowed():
    state = StabilizerState.from_stabilizer_list(
        ["ZZ", "ZZ"], allow_redundant=True, allow_underconstrained=True
    )
    assert state.is_valid()
    assert state.probabilities_dict() == {"00": 1.0}


def test_from_stabilizer_list_redundant_full_set_allowed():
    state = StabilizerState.from_stabilizer_list(["ZZ", "ZI", "IZ"], allow_redundant=True)
    assert state.probabilities_dict() == {"00": 1.0}


def test_from_stabilizer_list_underconstrained_raises():
    with pytest.raises(QiskitError, match="underconstrained"):
        StabilizerState.from_stabilizer_list(["ZZ"])


def test_from_stabilizer_list_underconstrained_allowed():
    state = StabilizerState.from_stabilizer_list(["ZZ"], allow_underconstrained=True)
    assert state.is_valid()
    assert state.probabilities_dict() == {"00": 1.0}

    state = StabilizerState.from_stabilizer_list(["X"], allow_underconstrained=True)
    assert state.probabilities_dict() == {"0": 0.5, "1": 0.5}


def test_from_stabilizer_list_non_commuting_raises():
    with pytest.raises(QiskitError, match="commute"):
        StabilizerState.from_stabilizer_list(["X", "Z"])


def test_from_stabilizer_list_empty_raises():
    with pytest.raises(QiskitError):
        StabilizerState.from_stabilizer_list([])


# ---------------------------------------------------------------------------
# dunder / representation / equality
# ---------------------------------------------------------------------------
def test_repr():
    state = bell_state()
    assert repr(state) == "StabilizerState(['+XX', '+ZZ'])" or repr(state) == (
        "StabilizerState(['+ZZ', '+XX'])"
    )
    assert repr(zero_state(1)) == "StabilizerState(['+Z'])"


def test_eq():
    assert zero_state(2) == zero_state(2)
    assert bell_state() == bell_state()
    assert zero_state(2) != bell_state()


def test_eq_different_generating_sets_not_equal():
    bell = bell_state()
    alt = StabilizerState.from_stabilizer_list(["XX", "-YY"])
    assert bell.equiv(alt)
    assert not (bell == alt)


def test_eq_invalid_other_type_raises():
    with pytest.raises(AttributeError):
        _ = bell_state() == "not a state"


def test_eq_different_qubit_counts_raises():
    with pytest.raises(ValueError):
        _ = zero_state(1) == zero_state(2)


def test_add_not_supported():
    state = zero_state(1)
    with pytest.raises(NotImplementedError):
        state._add(state)


def test_multiply_not_supported():
    state = zero_state(1)
    with pytest.raises(NotImplementedError):
        state._multiply(2)


# ---------------------------------------------------------------------------
# clifford property, is_valid, trace, purity
# ---------------------------------------------------------------------------
def test_clifford_property():
    state = bell_state()
    cliff = state.clifford
    assert isinstance(cliff, Clifford)
    assert cliff.num_qubits == 2
    assert cliff.is_unitary()


def test_is_valid():
    assert zero_state(1).is_valid()
    assert zero_state(1).is_valid(atol=1e-8, rtol=1e-8)
    invalid_cliff = Clifford(QuantumCircuit(1))
    invalid_cliff.stab_x[0][0] = False
    invalid_cliff.stab_z[0][0] = False
    assert not StabilizerState(invalid_cliff, validate=False).is_valid()


def test_trace_and_purity():
    state = bell_state()
    assert state.trace() == 1.0
    assert state.purity() == 1.0
    assert isinstance(state.trace(), float)
    assert isinstance(state.purity(), float)


def test_trace_and_purity_invalid_state_raise():
    invalid_cliff = Clifford(QuantumCircuit(1))
    invalid_cliff.stab_x[0][0] = False
    invalid_cliff.stab_z[0][0] = False
    state = StabilizerState(invalid_cliff, validate=False)
    with pytest.raises(QiskitError, match="not a valid quantum state"):
        state.trace()
    with pytest.raises(QiskitError, match="not a valid quantum state"):
        state.purity()


# ---------------------------------------------------------------------------
# to_operator / conjugate
# ---------------------------------------------------------------------------
def test_to_operator_bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    op = state.to_operator()
    assert isinstance(op, Operator)
    assert op.dim == (4, 4)
    assert op == Operator(qc)


def test_to_operator_zero_state():
    # For a StabilizerState the operator is the Clifford unitary of the state
    state = zero_state(2)
    op = state.to_operator()
    assert np.allclose(op.data, np.eye(4))


def test_conjugate():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    state = StabilizerState(qc)
    conj = state.conjugate()
    assert conj is not state
    assert conj.num_qubits == state.num_qubits
    # |+i> -> |+i>* = |-i>
    assert conj.clifford.stab_phase[0] == 1
    assert state.clifford.stab_phase[0] == 0
    # Probabilities unchanged for computational basis measurement
    assert conj.probabilities_dict() == state.probabilities_dict()


def test_conjugate_matches_statevector_conjugate():
    rng = np.random.default_rng(11)
    for n in (1, 2, 3):
        for _ in range(3):
            cliff = random_clifford(n, seed=int(rng.integers(1_000_000)))
            state = StabilizerState(cliff)
            sv = Statevector(cliff.to_operator() @ Statevector.from_int(0, 2**n))
            conj = state.conjugate()
            assert np.allclose(conj.probabilities(), np.abs(sv.conjugate().data) ** 2)


# ---------------------------------------------------------------------------
# tensor / expand
# ---------------------------------------------------------------------------
def test_tensor():
    qc = QuantumCircuit(1)
    qc.h(0)
    plus = StabilizerState(qc)
    zero = zero_state(1)
    result = zero.tensor(plus)
    assert result.num_qubits == 1  # op_shape num_qubits is None for tensor products
    assert result.clifford.num_qubits == 2
    assert result.probabilities_dict() == {"00": 0.5, "01": 0.5}


def test_expand():
    qc = QuantumCircuit(1)
    qc.h(0)
    plus = StabilizerState(qc)
    zero = zero_state(1)
    result = zero.expand(plus)
    assert result.clifford.num_qubits == 2
    assert result.probabilities_dict() == {"00": 0.5, "10": 0.5}


def test_tensor_and_expand_with_clifford():
    qc = QuantumCircuit(1)
    qc.h(0)
    plus = StabilizerState(qc)
    zero = zero_state(1)
    assert zero.tensor(plus.clifford).clifford == zero.clifford.tensor(plus.clifford)
    assert zero.expand(plus.clifford).clifford == zero.clifford.expand(plus.clifford)


def test_tensor_with_pauli():
    zero = zero_state(1)
    result = zero.tensor(Pauli("X"))
    assert result.clifford.num_qubits == 2
    assert result.probabilities_dict() == {"01": 1.0}


def test_tensor_invalid_raises():
    with pytest.raises(QiskitError):
        zero_state(1).tensor("not valid")


def test_expand_invalid_raises():
    with pytest.raises(TypeError):
        zero_state(1).expand(123)


def test_tensor_of_bell_states():
    bell = bell_state()
    result = bell.tensor(bell)
    assert result.clifford.num_qubits == 4
    probs = result.probabilities_dict(qargs=[0, 1, 2, 3])
    assert probs == {
        "0000": 0.25,
        "1100": 0.25,
        "0011": 0.25,
        "1111": 0.25,
    }


# ---------------------------------------------------------------------------
# evolve
# ---------------------------------------------------------------------------
def test_evolve_by_clifford():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    # Evolve by H on qubit 0 -> |+> on qubit 0, |0> on qubit 1
    h_circ = QuantumCircuit(1)
    h_circ.h(0)
    h_cliff = Clifford(h_circ)
    result = state.evolve(h_cliff, qargs=[0])
    assert result.probabilities_dict() == {"00": 0.5, "01": 0.5}
    # original unchanged
    assert state.probabilities_dict() == {"01": 1.0}
    # Evolving qubit 1 gives |1> on qubit 0 and |+> on qubit 1
    result = state.evolve(h_cliff, qargs=[1])
    assert result.probabilities_dict() == {"01": 0.5, "11": 0.5}


def test_evolve_by_circuit():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    bell_circ = QuantumCircuit(2)
    bell_circ.h(0)
    bell_circ.cx(0, 1)
    result = state.evolve(bell_circ)
    assert result.probabilities_dict() == {"00": 0.5, "11": 0.5}


def test_evolve_by_stabilizer_state():
    state = zero_state(2)
    other = StabilizerState(QuantumCircuit(2))
    result = state.evolve(other)
    assert result == state


def test_evolve_by_pauli():
    state = zero_state(1)
    result = state.evolve(Pauli("X"))
    assert result.probabilities_dict() == {"1": 1.0}


def test_evolve_qargs_mismatch_raises():
    state = bell_state()
    with pytest.raises(QiskitError):
        state.evolve(Clifford(QuantumCircuit(1)), qargs=[0, 1])


def test_evolve_dimension_mismatch_raises():
    with pytest.raises(QiskitError):
        zero_state(1).evolve(Clifford(QuantumCircuit(2)))


def test_evolve_invalid_raises():
    with pytest.raises(QiskitError):
        zero_state(1).evolve("not valid")


# ---------------------------------------------------------------------------
# expectation_value
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "pauli,expected",
    [
        ("Z", 1),
        ("X", 0),
        ("Y", 0),
        ("I", 1),
        ("-Z", -1),
        ("iZ", 1j),
        ("-iZ", -1j),
    ],
)
def test_expectation_value_single_qubit_zero_state(pauli, expected):
    state = zero_state(1)
    assert state.expectation_value(Pauli(pauli)) == expected


def test_expectation_value_bell():
    state = bell_state()
    assert state.expectation_value(Pauli("ZZ")) == 1
    assert state.expectation_value(Pauli("XX")) == 1
    assert state.expectation_value(Pauli("YY")) == -1
    assert state.expectation_value(Pauli("ZI")) == 0
    assert state.expectation_value(Pauli("IZ")) == 0
    assert state.expectation_value(Pauli("YX")) == 0
    assert state.expectation_value(Pauli("XY")) == 0


def test_expectation_value_with_qargs():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.x(2)
    state = StabilizerState(qc)
    assert state.expectation_value(Pauli("Z"), qargs=[2]) == -1
    assert state.expectation_value(Pauli("X"), qargs=[2]) == 0
    assert state.expectation_value(Pauli("ZZ"), qargs=[0, 1]) == 1
    assert state.expectation_value(Pauli("XX"), qargs=[0, 1]) == 1
    assert state.expectation_value(Pauli("IZ"), qargs=[2, 1]) == -1
    assert state.expectation_value(Pauli("ZI"), qargs=[2, 1]) == 0


def test_expectation_value_sparse_pauli_op():
    state = bell_state()
    op = SparsePauliOp(["ZZ", "XX", "ZI"], [1.0, 2.0, 3.0])
    result = state.expectation_value(op)
    assert result == pytest.approx(3.0)

    op = SparsePauliOp(["ZZ", "XX"], [1j, 2.0])
    result = state.expectation_value(op)
    assert result == pytest.approx(1j + 2.0)


def test_expectation_value_sparse_pauli_op_with_qargs():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    op = SparsePauliOp(["Z", "X"], [1.0, 2.0])
    # Z on qubit 0 -> -1, X on qubit 0 -> 0
    assert state.expectation_value(op, qargs=[0]) == pytest.approx(-1.0)


def test_expectation_value_invalid_operator_raises():
    state = zero_state(1)
    with pytest.raises(QiskitError, match="not a Pauli or SparsePauliOp"):
        state.expectation_value("not a pauli")


def test_expectation_value_pauli_helper_invalid_raises():
    state = zero_state(1)
    with pytest.raises(QiskitError, match="not a Pauli operator"):
        state._expectation_value_pauli("not a pauli")


def test_expectation_value_short_pauli_raises():
    state = zero_state(2)
    with pytest.raises(IndexError):
        state.expectation_value(Pauli("Z"))


def test_expectation_value_matches_statevector():
    rng = np.random.default_rng(1234)
    for n in (1, 2, 3):
        for _ in range(4):
            cliff = random_clifford(n, seed=int(rng.integers(1_000_000)))
            state = StabilizerState(cliff)
            sv = Statevector(cliff.to_operator() @ Statevector.from_int(0, 2**n))
            for _ in range(4):
                pauli = random_pauli(n, seed=int(rng.integers(1_000_000)))
                assert state.expectation_value(pauli) == pytest.approx(
                    sv.expectation_value(pauli)
                )


# ---------------------------------------------------------------------------
# equiv
# ---------------------------------------------------------------------------
def test_equiv_same_state_different_generators():
    bell = bell_state()
    alt = StabilizerState.from_stabilizer_list(["XX", "-YY"])
    assert bell.equiv(alt)
    assert alt.equiv(bell)


def test_equiv_accepts_clifford_and_circuit():
    bell = bell_state()
    assert bell.equiv(bell.clifford)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    assert bell.equiv(qc)


def test_equiv_false_for_different_states():
    assert not zero_state(2).equiv(bell_state())
    assert not bell_state().equiv(zero_state(2))


def test_equiv_false_for_different_qubit_counts():
    assert not bell_state().equiv(zero_state(1))


def test_equiv_false_for_invalid_input():
    assert not bell_state().equiv("not a state")


def test_equiv_ghz():
    ghz = ghz_state(3)
    alt = StabilizerState.from_stabilizer_list(["XXX", "ZZI", "ZIZ"])
    assert ghz.equiv(alt)
    assert alt.equiv(ghz)
    # Sign flip changes the state
    flipped = StabilizerState.from_stabilizer_list(["XXX", "-ZZI", "IZZ"])
    assert not ghz.equiv(flipped)


def test_equiv_anticommuting_generators_returns_false():
    # |+>|+> stabilizers XI, IX vs |0>|0> stabilizers ZI, IZ
    plus = StabilizerState.from_stabilizer_list(["XI", "IX"])
    zero = zero_state(2)
    assert not plus.equiv(zero)
    assert not zero.equiv(plus)


# ---------------------------------------------------------------------------
# probabilities / probabilities_dict / probabilities_dict_from_bitstring
# ---------------------------------------------------------------------------
def test_probabilities_dict_and_array():
    state = bell_state()
    assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}
    assert np.allclose(state.probabilities(), [0.5, 0.0, 0.0, 0.5])


def test_probabilities_deterministic_state():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    assert state.probabilities_dict() == {"01": 1.0}
    assert np.allclose(state.probabilities(), [0.0, 1.0, 0.0, 0.0])


def test_probabilities_with_qargs():
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.h(1)
    state = StabilizerState(qc)
    assert state.probabilities_dict() == {"001": 0.5, "011": 0.5}
    assert state.probabilities_dict(qargs=[0, 1]) == {"01": 0.5, "11": 0.5}
    assert state.probabilities_dict(qargs=[1, 0]) == {"10": 0.5, "11": 0.5}
    assert state.probabilities_dict(qargs=[2]) == {"0": 1.0}
    assert np.allclose(state.probabilities(qargs=[0, 1]), [0.0, 0.5, 0.0, 0.5])
    assert np.allclose(state.probabilities(qargs=[1, 0]), [0.0, 0.0, 0.5, 0.5])


def test_probabilities_decimals():
    state = bell_state()
    assert state.probabilities_dict(decimals=0) == {"00": 0.0, "11": 0.0}
    assert state.probabilities_dict(decimals=1) == {"00": 0.5, "11": 0.5}
    assert np.allclose(state.probabilities(decimals=1), [0.5, 0.0, 0.0, 0.5])


def test_probabilities_dict_from_bitstring():
    state = bell_state()
    assert state.probabilities_dict_from_bitstring("00") == {"00": 0.5}
    assert state.probabilities_dict_from_bitstring("11") == {"11": 0.5}
    assert state.probabilities_dict_from_bitstring("01") == {"01": 0.0}
    assert state.probabilities_dict_from_bitstring("10") == {"10": 0.0}


def test_probabilities_dict_from_bitstring_with_qargs():
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.h(1)
    state = StabilizerState(qc)
    assert state.probabilities_dict_from_bitstring("10", qargs=[0, 1]) == {"10": 0.0}
    assert state.probabilities_dict_from_bitstring("01", qargs=[0, 1]) == {"01": 0.5}
    assert state.probabilities_dict_from_bitstring("10", qargs=[1, 0]) == {"10": 0.5}
    assert state.probabilities_dict_from_bitstring("01", qargs=[1, 0]) == {"01": 0.0}


def test_probabilities_dict_from_bitstring_decimals():
    state = bell_state()
    assert state.probabilities_dict_from_bitstring("00", decimals=0) == {"00": 0.0}
    assert state.probabilities_dict_from_bitstring("00", decimals=3) == {"00": 0.5}


def test_probabilities_dict_from_bitstring_consistent_with_full_dict():
    rng = np.random.default_rng(7)
    for n in (1, 2, 3):
        for _ in range(4):
            cliff = random_clifford(n, seed=int(rng.integers(1_000_000)))
            state = StabilizerState(cliff)
            full = state.probabilities_dict()
            for qargs in (None, list(range(n)), list(reversed(range(n)))):
                d = state.probabilities_dict(qargs=qargs)
                for key, value in d.items():
                    assert state.probabilities_dict_from_bitstring(key, qargs=qargs) == {
                        key: value
                    }
            for _ in range(4):
                bits = "".join(str(x) for x in rng.integers(2, size=n))
                assert state.probabilities_dict_from_bitstring(bits) == {
                    bits: full.get(bits, 0.0)
                }


def test_probabilities_sum_to_one_random_states():
    rng = np.random.default_rng(42)
    for n in (1, 2, 3):
        for _ in range(4):
            cliff = random_clifford(n, seed=int(rng.integers(1_000_000)))
            state = StabilizerState(cliff)
            probs = state.probabilities()
            assert probs.shape == (2**n,)
            assert probs.sum() == pytest.approx(1.0)
            assert np.all(probs >= 0)
            expected = np.zeros(2**n)
            for key, value in state.probabilities_dict().items():
                expected[int(key, 2)] = value
            assert np.allclose(probs, expected)


def test_probabilities_empty_qargs():
    state = bell_state()
    assert state.probabilities_dict(qargs=[]) == {"": 1.0}
    assert state.probabilities_dict_from_bitstring("", qargs=[]) == {"": 1.0}


def test_probabilities_empty_qargs_array_raises():
    state = bell_state()
    with pytest.raises(ValueError):
        state.probabilities(qargs=[])


def test_probabilities_short_bitstring_raises():
    state = bell_state()
    with pytest.raises(IndexError):
        state.probabilities_dict_from_bitstring("0")


def test_probabilities_out_of_range_qargs_raises():
    state = bell_state()
    with pytest.raises(IndexError):
        state.probabilities_dict(qargs=[5])


def test_probabilities_matches_statevector():
    rng = np.random.default_rng(99)
    for n in (1, 2, 3):
        for _ in range(3):
            cliff = random_clifford(n, seed=int(rng.integers(1_000_000)))
            state = StabilizerState(cliff)
            sv = Statevector(cliff.to_operator() @ Statevector.from_int(0, 2**n))
            assert np.allclose(state.probabilities(), np.abs(sv.data) ** 2)


# ---------------------------------------------------------------------------
# measure / sample_memory / reset
# ---------------------------------------------------------------------------
def test_measure_returns_outcome_and_collapsed_state():
    state = bell_state()
    state.seed(42)
    outcome, collapsed = state.measure()
    assert outcome in ("00", "11")
    assert collapsed.probabilities_dict() == {outcome: 1.0}
    # Original state is unchanged
    assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}


def test_measure_is_deterministic_with_seed():
    state = bell_state()
    state.seed(123)
    out1, _ = state.measure()
    state.seed(123)
    out2, _ = state.measure()
    assert out1 == out2


def test_measure_deterministic_state():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    outcome, collapsed = state.measure()
    assert outcome == "01"
    assert collapsed.probabilities_dict() == {"01": 1.0}


def test_measure_with_qargs_and_ordering():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    assert state.measure([0])[0] == "1"
    assert state.measure([1])[0] == "0"
    assert state.measure([0, 1])[0] == "01"
    assert state.measure([1, 0])[0] == "10"


def test_measure_empty_qargs():
    state = bell_state()
    outcome, collapsed = state.measure([])
    assert outcome == ""
    assert collapsed == state


def test_sample_memory_deterministic():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    memory = state.sample_memory(5)
    assert memory == ["01"] * 5


def test_sample_memory_bell():
    state = bell_state()
    state.seed(7)
    memory = state.sample_memory(20)
    assert len(memory) == 20
    assert set(memory) <= {"00", "11"}


def test_sample_memory_reproducible():
    state = bell_state()
    state.seed(5)
    m1 = state.sample_memory(10)
    state.seed(5)
    m2 = state.sample_memory(10)
    assert m1 == m2


def test_sample_memory_zero_shots():
    state = bell_state()
    assert state.sample_memory(0) == []


def test_sample_memory_with_qargs():
    state = ghz_state(3)
    state.seed(3)
    memory = state.sample_memory(10, [0, 1])
    assert len(memory) == 10
    assert set(memory) <= {"00", "11"}


def test_reset_all():
    state = bell_state()
    reset = state.reset()
    assert reset.probabilities_dict() == {"00": 1.0}
    assert reset.clifford.num_qubits == 2
    # original unchanged
    assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}


def test_reset_single_qubit():
    state = bell_state()
    state.seed(1)
    reset = state.reset([0])
    # Qubit 0 is reset to |0>, so the state must be |00>
    assert reset.probabilities_dict([0]) == {"0": 1.0}
    state.seed(1)
    reset = state.reset([1])
    assert reset.probabilities_dict([1]) == {"0": 1.0}


def test_reset_empty_qargs():
    state = bell_state()
    reset = state.reset([])
    assert reset == state
    assert reset is not state


def test_reset_deterministic_state():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    reset = state.reset([0])
    assert reset.probabilities_dict() == {"00": 1.0}
    # resetting qubit 1 (already 0) leaves qubit 0 as 1
    reset = state.reset([1])
    assert reset.probabilities_dict() == {"01": 1.0}


def test_reset_ghz_qubit_zero():
    state = ghz_state(3)
    state.seed(0)
    reset = state.reset([0])
    assert reset.probabilities_dict([0]) == {"0": 1.0}
    assert reset.is_valid()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def test_phase_exponent_values():
    assert StabilizerState._phase_exponent(0, 0, 0, 0) == 0
    assert StabilizerState._phase_exponent(1, 0, 0, 1) == 3
    assert StabilizerState._phase_exponent(0, 1, 1, 0) == 1
    assert StabilizerState._phase_exponent(1, 1, 1, 1) == 0


def test_phase_exponent_invalid_raises():
    with pytest.raises(QiskitError, match="Invalid rowsum phase exponent"):
        StabilizerState._phase_exponent(0, 1, 2, 0)


def test_rowsum_commuting_paulis():
    result_pauli, result_phase = StabilizerState._rowsum(Pauli("XI"), 0, Pauli("IX"), 0)
    assert result_pauli == Pauli("XX")
    assert result_phase == 0

    result_pauli, result_phase = StabilizerState._rowsum(Pauli("Z"), 0, Pauli("Z"), 0)
    assert result_pauli == Pauli("I")
    assert result_phase == 0

    result_pauli, result_phase = StabilizerState._rowsum(Pauli("Z"), 1, Pauli("Z"), 0)
    assert result_pauli == Pauli("I")
    assert result_phase == 1


def test_rowsum_anticommuting_raises():
    with pytest.raises(QiskitError, match="Invalid rowsum"):
        StabilizerState._rowsum(Pauli("X"), 0, Pauli("Z"), 0)
    with pytest.raises(QiskitError, match="Invalid rowsum"):
        StabilizerState._rowsum(Pauli("Z"), 0, Pauli("X"), 0)


def test_rowsum_matches_pauli_product():
    rng = np.random.default_rng(3)
    checked = 0
    for _ in range(40):
        a = random_pauli(3, seed=int(rng.integers(1_000_000)))
        b = random_pauli(3, seed=int(rng.integers(1_000_000)))
        if not a.commutes(b):
            continue
        prod = a @ b
        result_pauli, result_phase = StabilizerState._rowsum(a.copy(), a.phase, b, b.phase)
        assert np.array_equal(result_pauli.x, prod.x)
        assert np.array_equal(result_pauli.z, prod.z)
        assert (a.phase + b.phase + 2 * result_phase) % 4 == prod.phase
        checked += 1
    assert checked > 0


def test_rowsum_nondeterministic_updates_clifford():
    state = bell_state()
    cliff = state.clifford.copy()
    # rows: 0=+IZ, 1=+XI (destabilizers), 2=+XX, 3=+ZZ (stabilizers)
    # destab row 1 (+XI) commutes with stab row 2 (+XX)
    StabilizerState._rowsum_nondeterministic(cliff, 1, 2)
    # +XI * +XX = +IX
    assert np.array_equal(cliff.x[1], np.array([True, False]))
    assert np.array_equal(cliff.z[1], np.array([False, False]))
    assert cliff.phase[1] == 0


def test_rowsum_nondeterministic_anticommuting_raises():
    state = bell_state()
    cliff = state.clifford.copy()
    # destab row 0 (+IZ) anticommutes with stab row 2 (+XX)
    with pytest.raises(QiskitError, match="Invalid rowsum"):
        StabilizerState._rowsum_nondeterministic(cliff, 0, 2)


def test_rowsum_deterministic():
    state = bell_state()
    cliff = state.clifford.copy()
    aux = Pauli("II")
    result = StabilizerState._rowsum_deterministic(cliff, aux, 3)
    # aux * (+ZZ) = +ZZ
    assert result == Pauli("ZZ")
    assert result.phase == 0
    # The input aux is mutated in place
    assert aux == Pauli("ZZ")


def test_rowsum_deterministic_phase():
    state = bell_state()
    cliff = state.clifford.copy()
    aux = Pauli("iII")
    result = StabilizerState._rowsum_deterministic(cliff, aux, 3)
    assert result == Pauli("-iZZ")
    assert result.phase == 1


def test_measure_and_update_deterministic():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    outcome = state._measure_and_update(0, 0)
    assert outcome == 1
    outcome = state._measure_and_update(1, 0)
    assert outcome == 0


def test_measure_and_update_nondeterministic():
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    outcome = state._measure_and_update(0, 0)
    assert outcome == 0
    assert state.probabilities_dict() == {"0": 1.0}

    state = StabilizerState(QuantumCircuit(1))
    state._data = Clifford(QuantumCircuit(1))
    qc_h = QuantumCircuit(1)
    qc_h.h(0)
    state = StabilizerState(qc_h)
    outcome = state._measure_and_update(0, 1)
    assert outcome == 1
    assert state.probabilities_dict() == {"1": 1.0}


def test_measure_and_update_deterministic_multi_row():
    # A state where the deterministic measurement requires summing multiple rows
    state = StabilizerState.from_stabilizer_list(["-ZII", "-ZXX", "-IZZ"])
    outcome = state._measure_and_update(2, 0)
    assert outcome == 1


def test_get_probabilities_dict_internal():
    state = bell_state()
    probs = state._get_probabilities_dict()
    assert probs == {"00": 0.5, "11": 0.5}
    probs = state._get_probabilities_dict(outcome_bitstring="00")
    assert probs == {"00": 0.5}
    probs = state._get_probabilities_dict(decimals=0)
    assert probs == {"00": 0.0, "11": 0.0}


# ---------------------------------------------------------------------------
# Misc inherited behavior
# ---------------------------------------------------------------------------
def test_copy_is_deep():
    state = bell_state()
    copied = state.copy()
    assert copied == state
    assert copied is not state
    assert copied._data is not state._data


def test_num_qubits_and_dim():
    state = bell_state()
    assert state.num_qubits == 2
    assert state.dim == 1
    assert state.dims() == ()


def test_seed_accepts_generator():
    state = bell_state()
    gen = np.random.default_rng(123)
    state.seed(gen)
    out1, _ = state.measure()
    gen2 = np.random.default_rng(123)
    state.seed(gen2)
    out2, _ = state.measure()
    assert out1 == out2


def test_sample_counts():
    state = bell_state()
    state.seed(4)
    counts = state.sample_counts(30)
    assert sum(counts.values()) == 30
    assert set(counts) <= {"00", "11"}


# ---------------------------------------------------------------------------
# Additional edge cases and invariants
# ---------------------------------------------------------------------------
def test_conjugate_is_involution():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    state = StabilizerState(qc)
    assert state.conjugate().conjugate() == state
    assert state.conjugate().clifford == state.clifford.conjugate()


def test_to_operator_matches_clifford_to_operator():
    rng = np.random.default_rng(1)
    for _ in range(5):
        cliff = random_clifford(2, seed=int(rng.integers(1_000_000)))
        state = StabilizerState(cliff)
        assert np.allclose(
            state.to_operator().data, Clifford(state.clifford).to_operator().data
        )


def test_to_operator_is_unitary():
    rng = np.random.default_rng(2)
    for n in (1, 2, 3):
        cliff = random_clifford(n, seed=int(rng.integers(1_000_000)))
        state = StabilizerState(cliff)
        mat = state.to_operator().data
        assert np.allclose(mat @ mat.conj().T, np.eye(2**n))


def test_measure_subset_outcome_length():
    state = bell_state()
    state.seed(0)
    outcome, collapsed = state.measure([1])
    assert len(outcome) == 1
    assert outcome in ("0", "1")
    assert collapsed.probabilities_dict([1]) == {outcome: 1.0}


def test_measure_ghz_subset():
    state = ghz_state(3)
    state.seed(1)
    outcome, collapsed = state.measure([0, 1])
    assert len(outcome) == 2
    assert collapsed.probabilities_dict([0, 1]) == {outcome: 1.0}
    assert collapsed.is_valid()


def test_sample_memory_empty_qargs():
    state = bell_state()
    assert state.sample_memory(3, []) == ["", "", ""]


def test_probabilities_shape_with_qargs():
    state = bell_state()
    assert state.probabilities(qargs=[0]).shape == (2,)
    assert state.probabilities(qargs=[0, 1]).shape == (4,)
    assert state.probabilities(qargs=(0,)).shape == (2,)
    assert state.probabilities(qargs=range(2)).shape == (4,)


def test_probabilities_dict_accepts_tuple_and_range_qargs():
    state = bell_state()
    assert state.probabilities_dict(qargs=(0, 1)) == {"00": 0.5, "11": 0.5}
    assert state.probabilities_dict(qargs=range(2)) == {"00": 0.5, "11": 0.5}


def test_probabilities_dict_from_bitstring_bad_character_raises():
    state = bell_state()
    with pytest.raises(ValueError):
        state.probabilities_dict_from_bitstring("0a")


def test_probabilities_dict_matches_statevector_with_qargs():
    rng = np.random.default_rng(21)
    for n in (2, 3):
        for _ in range(4):
            cliff = random_clifford(n, seed=int(rng.integers(1_000_000)))
            state = StabilizerState(cliff)
            sv = Statevector(cliff.to_operator() @ Statevector.from_int(0, 2**n))
            for qargs in (None, list(range(n)), list(reversed(range(n)))):
                d = state.probabilities_dict(qargs=qargs)
                dsv = sv.probabilities_dict(qargs=qargs)
                assert set(d) == {str(k) for k in dsv}
                for key, value in d.items():
                    assert value == pytest.approx(dsv[key])


def test_probabilities_dict_from_bitstring_ghz():
    state = ghz_state(3)
    assert state.probabilities_dict_from_bitstring("000") == {"000": 0.5}
    assert state.probabilities_dict_from_bitstring("111") == {"111": 0.5}
    for bits in ("001", "010", "100", "011", "101", "110"):
        assert state.probabilities_dict_from_bitstring(bits) == {bits: 0}


def test_probabilities_dict_from_bitstring_three_qubit_reordered():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.h(1)
    qc.x(2)
    state = StabilizerState(qc)
    assert state.probabilities_dict(qargs=[2, 0, 1]) == {
        "001": 0.25,
        "101": 0.25,
        "011": 0.25,
        "111": 0.25,
    }
    assert state.probabilities_dict_from_bitstring("101", qargs=[2, 0, 1]) == {"101": 0.25}
    assert state.probabilities_dict_from_bitstring("000", qargs=[2, 0, 1]) == {"000": 0.0}


def test_expectation_value_sparse_pauli_op_with_phases():
    from qiskit.quantum_info import PauliList

    state = bell_state()
    paulis = PauliList(["ZZ", "XX"])
    paulis.phase = np.array([1, 2])  # iZZ, -XX
    spo = SparsePauliOp(paulis, [1.0, 1.0])
    # The phases are absorbed into the coefficients: -i * ZZ - XX
    # expval = -i * 1 + (-1) * 1 = -1 - i
    assert state.expectation_value(spo) == pytest.approx(-1 - 1j)


def test_expectation_value_sparse_pauli_op_zero_coeffs():
    state = bell_state()
    spo = SparsePauliOp(["ZZ", "XX"], [0.0, 0.0])
    assert state.expectation_value(spo) == pytest.approx(0.0)


def test_expectation_value_identity_sparse_pauli_op():
    state = bell_state()
    spo = SparsePauliOp(["II"], [3.0])
    assert state.expectation_value(spo) == pytest.approx(3.0)


def test_expectation_value_pauli_with_phase_on_qargs():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.x(2)
    state = StabilizerState(qc)
    assert state.expectation_value(Pauli("iZ"), qargs=[2]) == pytest.approx(-1j)
    assert state.expectation_value(Pauli("-Z"), qargs=[2]) == pytest.approx(1.0)
    assert state.expectation_value(Pauli("iX"), qargs=[2]) == pytest.approx(0.0)


def test_expectation_value_qargs_longer_than_pauli_raises():
    state = zero_state(2)
    with pytest.raises(IndexError):
        state.expectation_value(Pauli("Z"), qargs=[0, 1])


def test_expectation_value_pauli_longer_than_state_ignores_extras():
    # Only the first num_qubits positions of the Pauli are used
    state = zero_state(2)
    assert state.expectation_value(Pauli("ZZZ")) == state.expectation_value(Pauli("ZZ"))
    assert state.expectation_value(Pauli("ZZZ")) == 1


def test_equiv_with_pauli_input():
    zero = zero_state(1)
    assert zero.equiv(Pauli("Z"))
    assert zero.equiv(Pauli("-Z"))
    assert not zero.equiv(Pauli("X"))


def test_equiv_commuting_but_different_eigenvalue_returns_false():
    zero = zero_state(2)
    flipped = StabilizerState.from_stabilizer_list(["-ZI", "IZ"])
    assert not zero.equiv(flipped)
    assert not flipped.equiv(zero)


def test_equiv_accepts_tuple_stabilizer_list():
    state = StabilizerState.from_stabilizer_list(("ZZ", "ZI"))
    assert state.equiv(zero_state(2))


def test_reset_returns_new_object():
    state = bell_state()
    reset = state.reset([0])
    assert reset is not state
    assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}


def test_reset_qubit_is_zero_after_reset():
    state = ghz_state(3)
    for seed in range(4):
        copy = state.copy()
        copy.seed(seed)
        reset = copy.reset([1])
        assert reset.probabilities_dict([1]) == {"0": 1.0}
        assert reset.is_valid()


def test_reset_tuple_qargs():
    state = bell_state()
    reset = state.reset((0,))
    assert reset.probabilities_dict([0]) == {"0": 1.0}


def test_reset_all_ignores_seed():
    state = bell_state()
    state.seed(0)
    r1 = state.reset()
    state.seed(99)
    r2 = state.reset()
    assert r1 == r2
    assert r1.probabilities_dict() == {"00": 1.0}


def test_measure_and_update_nondeterministic_multiple_anticommuting_rows():
    # Both stabilizers YY and XX anti-commute with Z on qubit 0
    state = StabilizerState.from_stabilizer_list(["YY", "XX"])
    assert np.count_nonzero(state.clifford.stab_x[:, 0]) == 2
    outcome = state._measure_and_update(0, 1)
    assert outcome == 1
    # After measurement, qubit 0 is deterministic
    assert not np.any(state.clifford.stab_x[:, 0])
    assert state.probabilities_dict([0]) == {"1": 1.0}
    assert state.is_valid()


def test_measure_and_update_deterministic_does_not_modify_state():
    state = zero_state(2)
    before = state.copy()
    outcome = state._measure_and_update(0, 0)
    assert outcome == 0
    assert state == before


def test_phase_exponent_all_binary_inputs_in_range():
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    phase = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    assert phase in (0, 1, 3)


def test_rowsum_returns_phase_zero_or_one():
    for a_str, b_str in (("XI", "IX"), ("Z", "Z"), ("X", "X"), ("Y", "Y")):
        _, phase = StabilizerState._rowsum(Pauli(a_str), 0, Pauli(b_str), 0)
        assert phase in (0, 1)


def test_rowsum_deterministic_does_not_modify_clifford():
    state = bell_state()
    cliff = state.clifford.copy()
    before = cliff.copy()
    StabilizerState._rowsum_deterministic(cliff, Pauli("II"), 3)
    assert cliff == before


def test_rowsum_nondeterministic_phase_update():
    state = bell_state()
    cliff = state.clifford.copy()
    # destab row 1 (+XI) with stab row 3 (+ZZ) anticommute -> error
    with pytest.raises(QiskitError):
        StabilizerState._rowsum_nondeterministic(cliff, 1, 3)
    # destab row 0 (+IZ) with stab row 3 (+ZZ) commute -> +ZI
    cliff = state.clifford.copy()
    StabilizerState._rowsum_nondeterministic(cliff, 0, 3)
    assert np.array_equal(cliff.x[0], np.array([False, False]))
    assert np.array_equal(cliff.z[0], np.array([False, True]))
    assert cliff.phase[0] == 0


def test_from_stabilizer_list_returns_stabilizer_state():
    result = StabilizerState.from_stabilizer_list(["ZZ", "ZI"])
    assert isinstance(result, StabilizerState)
    assert result.num_qubits == 2
    assert result.is_valid()


def test_seed_none_resets_rng():
    state = bell_state()
    state.seed(1)
    state.seed(None)
    # Should not raise and should still be able to sample
    memory = state.sample_memory(3)
    assert len(memory) == 3
    assert set(memory) <= {"00", "11"}


def test_clifford_property_returns_underlying_data():
    state = bell_state()
    assert state.clifford is state._data


def test_probabilities_dict_values_are_floats():
    state = bell_state()
    for value in state.probabilities_dict().values():
        assert isinstance(value, float)


def test_probabilities_array_dtype_is_float():
    state = bell_state()
    assert np.issubdtype(state.probabilities().dtype, np.floating)
