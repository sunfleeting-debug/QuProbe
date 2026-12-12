"""Deterministic pytest suite for qiskit.quantum_info.states.stabilizerstate.

All symbols are imported from the real installed package, never from
``target_source_readonly``.
"""

from __future__ import annotations

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator, Pauli, SparsePauliOp, Statevector
from qiskit.quantum_info.states.stabilizerstate import StabilizerState


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def bell_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def ghz_circuit(n: int = 3) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc


def plus_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(1)
    qc.h(0)
    return qc


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------
class TestConstruction:
    def test_from_circuit(self):
        state = StabilizerState(bell_circuit())
        assert state.num_qubits == 2
        assert state.is_valid() is True
        assert state.clifford.num_qubits == 2

    def test_from_stabilizer_state(self):
        original = StabilizerState(bell_circuit())
        copy = StabilizerState(original)
        assert copy == original
        assert copy.num_qubits == 2

    def test_from_pauli(self):
        state = StabilizerState(Pauli("X"))
        assert state.num_qubits == 1
        assert state.probabilities_dict() == {"1": 1}

    def test_from_clifford(self):
        clifford = Clifford(np.eye(2))
        state = StabilizerState(clifford)
        assert state.num_qubits == 1
        assert state.clifford is not None
        assert state.probabilities_dict() == {"0": 1}

    def test_from_instruction(self):
        instr = Instruction("h", 1, 0, [])
        state = StabilizerState(instr)
        assert state.num_qubits == 1
        assert state.is_valid()

    def test_validate_flag_is_forwarded(self):
        # validate=False must still build a workable state.
        state = StabilizerState(bell_circuit(), validate=False)
        assert state.num_qubits == 2
        assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_invalid_data_raises(self):
        with pytest.raises(QiskitError):
            StabilizerState("this is not a stabilizer state")

    def test_from_stabilizer_list(self):
        state = StabilizerState.from_stabilizer_list(["ZXX", "-XYX", "+ZYY"])
        assert state.num_qubits == 3
        assert state.is_valid()
        # the provided stabilizers must have expectation value +1
        for label in ("ZXX", "-XYX", "+ZYY"):
            assert state.expectation_value(Pauli(label)) == pytest.approx(1)

    def test_from_stabilizer_list_redundant(self):
        with pytest.raises(QiskitError):
            StabilizerState.from_stabilizer_list(["XX", "ZZ", "XX"])
        state = StabilizerState.from_stabilizer_list(["XX", "ZZ", "XX"], allow_redundant=True)
        assert state.num_qubits == 2
        assert state.is_valid()
        assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_from_stabilizer_list_underconstrained(self):
        state = StabilizerState.from_stabilizer_list(["ZZ"], allow_underconstrained=True)
        assert state.num_qubits == 2
        assert state.is_valid()
        assert sum(state.probabilities_dict().values()) == pytest.approx(1)


# ---------------------------------------------------------------------------
# dunder / simple properties
# ---------------------------------------------------------------------------
class TestDundersAndProperties:
    def test_eq_true_and_false(self):
        assert StabilizerState(bell_circuit()) == StabilizerState(bell_circuit())
        assert not (StabilizerState(QuantumCircuit(2)) == StabilizerState(bell_circuit()))

    def test_repr(self):
        text = repr(StabilizerState(bell_circuit()))
        assert text.startswith("StabilizerState(")
        assert "XX" in text and "ZZ" in text

    def test_clifford_property(self):
        state = StabilizerState(bell_circuit())
        assert isinstance(state.clifford, Clifford)
        assert state.clifford.num_qubits == 2
        # the property returns the live internal object
        assert state.clifford is state._data

    def test_is_valid_returns_bool(self):
        assert StabilizerState(QuantumCircuit(3)).is_valid() is True

    def test_add_not_supported(self):
        state = StabilizerState(QuantumCircuit(1))
        with pytest.raises(NotImplementedError):
            state._add(state)
        with pytest.raises(NotImplementedError):
            state + state

    def test_multiply_not_supported(self):
        state = StabilizerState(QuantumCircuit(1))
        with pytest.raises(NotImplementedError):
            state._multiply(2)
        with pytest.raises(NotImplementedError):
            state * 2


# ---------------------------------------------------------------------------
# trace / purity / operator
# ---------------------------------------------------------------------------
class TestTracePurityOperator:
    def test_trace_and_purity(self):
        state = StabilizerState(bell_circuit())
        assert state.trace() == 1.0
        assert state.purity() == 1.0

    def test_trace_raises_when_invalid(self, monkeypatch):
        state = StabilizerState(QuantumCircuit(1))
        monkeypatch.setattr(state, "is_valid", lambda *a, **k: False)
        with pytest.raises(QiskitError):
            state.trace()

    def test_purity_raises_when_invalid(self, monkeypatch):
        state = StabilizerState(QuantumCircuit(1))
        monkeypatch.setattr(state, "is_valid", lambda *a, **k: False)
        with pytest.raises(QiskitError):
            state.purity()

    def test_to_operator_bell(self):
        state = StabilizerState(bell_circuit())
        op = state.to_operator()
        assert isinstance(op, Operator)
        assert op.data.shape == (4, 4)
        expected = np.array([1, 0, 0, 1]) / np.sqrt(2)
        assert np.allclose(op.data[:, 0], expected)

    def test_to_operator_matches_statevector(self):
        for qc in (QuantumCircuit(2), bell_circuit()):
            state = StabilizerState(qc)
            op = state.to_operator()
            assert np.allclose(op.data[:, 0], Statevector(qc).data, atol=1e-12)

    def test_conjugate(self):
        state = StabilizerState(bell_circuit())
        conj = state.conjugate()
        assert isinstance(conj, StabilizerState)
        assert conj.num_qubits == state.num_qubits
        assert conj.probabilities_dict() == state.probabilities_dict()
        # conjugation is an involution
        assert conj.conjugate() == state
        # original untouched
        assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}


# ---------------------------------------------------------------------------
# tensor / expand / evolve
# ---------------------------------------------------------------------------
class TestTensorExpandEvolve:
    def test_tensor(self):
        zero = StabilizerState(QuantumCircuit(1))
        one = StabilizerState(Pauli("X"))
        combined = zero.tensor(one)
        assert combined.clifford.num_qubits == 2
        assert combined.probabilities_dict() == {"01": 1}

    def test_tensor_accepts_pauli(self):
        zero = StabilizerState(QuantumCircuit(1))
        combined = zero.tensor(Pauli("X"))
        assert combined.clifford.num_qubits == 2
        assert combined.probabilities_dict() == {"01": 1}

    def test_tensor_raises_for_bad_input(self):
        state = StabilizerState(QuantumCircuit(1))
        with pytest.raises(QiskitError):
            state.tensor("not a state")

    def test_expand(self):
        zero = StabilizerState(QuantumCircuit(1))
        one = StabilizerState(Pauli("X"))
        combined = zero.expand(one)
        assert combined.clifford.num_qubits == 2
        assert combined.probabilities_dict() == {"10": 1}

    def test_evolve_builds_bell(self):
        start = StabilizerState(QuantumCircuit(2))
        out = start.evolve(Clifford(bell_circuit()))
        assert out.num_qubits == 2
        assert out.probabilities_dict() == {"00": 0.5, "11": 0.5}
        assert out == StabilizerState(bell_circuit())
        # input state is not mutated
        assert start.probabilities_dict() == {"00": 1}

    def test_evolve_with_qargs(self):
        start = StabilizerState(QuantumCircuit(3))
        out = start.evolve(Clifford(bell_circuit()), qargs=[0, 1])
        assert out.num_qubits == 3
        assert out.probabilities_dict([0, 1]) == {"00": 0.5, "11": 0.5}
        assert out.probabilities_dict([2]) == {"0": 1}

    def test_evolve_with_circuit(self):
        start = StabilizerState(QuantumCircuit(2))
        assert start.evolve(bell_circuit()) == StabilizerState(bell_circuit())

    def test_evolve_dimension_mismatch(self):
        start = StabilizerState(QuantumCircuit(1))
        with pytest.raises(QiskitError):
            start.evolve(bell_circuit())


# ---------------------------------------------------------------------------
# expectation values
# ---------------------------------------------------------------------------
class TestExpectationValue:
    def test_pauli_expectation_values(self):
        state = StabilizerState(bell_circuit())
        assert state.expectation_value(Pauli("ZZ")) == pytest.approx(1)
        assert state.expectation_value(Pauli("XX")) == pytest.approx(1)
        assert state.expectation_value(Pauli("YY")) == pytest.approx(-1)
        assert state.expectation_value(Pauli("ZI")) == pytest.approx(0)
        assert state.expectation_value(Pauli("IZ")) == pytest.approx(0)

    def test_pauli_with_qargs(self):
        state = StabilizerState(bell_circuit())
        assert state.expectation_value(Pauli("Z"), qargs=[0]) == pytest.approx(0)
        assert state.expectation_value(Pauli("ZZ"), qargs=[0, 1]) == pytest.approx(1)

    def test_single_qubit_states(self):
        assert StabilizerState(QuantumCircuit(1)).expectation_value(Pauli("Z")) == pytest.approx(1)
        assert StabilizerState(Pauli("X")).expectation_value(Pauli("Z")) == pytest.approx(-1)

    def test_imaginary_phase(self):
        # expval of i*Y is i * expval(Y)
        state = StabilizerState(Pauli("X"))
        value = state.expectation_value(Pauli("Y", phase=1))
        assert value == pytest.approx(1j)

    def test_sparse_pauli_op(self):
        state = StabilizerState(bell_circuit())
        oper = SparsePauliOp(["ZZ", "XX"], coeffs=[1.0, 1.0])
        assert state.expectation_value(oper) == pytest.approx(2.0)
        oper2 = SparsePauliOp(["ZZ", "II"], coeffs=[0.5, 0.25])
        assert state.expectation_value(oper2) == pytest.approx(0.75)

    def test_invalid_operator_raises(self):
        state = StabilizerState(bell_circuit())
        with pytest.raises(QiskitError):
            state.expectation_value("ZZ")
        with pytest.raises(QiskitError):
            state._expectation_value_pauli("ZZ")


# ---------------------------------------------------------------------------
# equiv
# ---------------------------------------------------------------------------
class TestEquiv:
    def test_equivalent_generating_sets(self):
        a = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        b = StabilizerState(bell_circuit())
        assert a.equiv(b) is True
        assert b.equiv(a) is True

    def test_same_state_through_clifford(self):
        a = StabilizerState(Pauli("X"))
        b = StabilizerState.from_stabilizer_list(["-Z"])
        assert a.equiv(b) is True

    def test_different_states(self):
        assert StabilizerState(QuantumCircuit(1)).equiv(StabilizerState(Pauli("X"))) is False

    def test_anticommuting_generators(self):
        # |+> vs |0>: stabilizers X and Z anticommute -> False via commutation check
        plus = StabilizerState(plus_circuit())
        zero = StabilizerState(QuantumCircuit(1))
        assert plus.equiv(zero) is False

    def test_num_qubits_mismatch(self):
        two = StabilizerState(QuantumCircuit(2))
        one = StabilizerState(QuantumCircuit(1))
        assert two.equiv(one) is False

    def test_converts_non_stabilizer_state_input(self):
        zero = StabilizerState(QuantumCircuit(1))
        assert zero.equiv(Pauli("Z")) is True
        assert zero.equiv(Pauli("X")) is False


# ---------------------------------------------------------------------------
# probabilities
# ---------------------------------------------------------------------------
class TestProbabilities:
    def test_probabilities_dict_bell(self):
        state = StabilizerState(bell_circuit())
        assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_probabilities_array(self):
        state = StabilizerState(bell_circuit())
        probs = state.probabilities()
        assert isinstance(probs, np.ndarray)
        assert probs.shape == (4,)
        assert np.allclose(probs, [0.5, 0.0, 0.0, 0.5])

    def test_probabilities_subsystem(self):
        state = StabilizerState(ghz_circuit(3))
        probs = state.probabilities([0])
        assert probs.shape == (2,)
        assert np.allclose(probs, [0.5, 0.5])
        probs02 = state.probabilities([0, 2])
        assert probs02.shape == (4,)
        assert probs02.sum() == pytest.approx(1.0)

    def test_probabilities_dict_qargs(self):
        state = StabilizerState(ghz_circuit(3))
        assert state.probabilities_dict([0]) == {"0": 0.5, "1": 0.5}
        assert state.probabilities_dict([0, 1]) == {"00": 0.5, "11": 0.5}

    def test_probabilities_empty_qargs(self):
        state = StabilizerState(bell_circuit())
        assert state.probabilities_dict([]) == {"": 1.0}
        assert np.allclose(state.probabilities([]), [1.0])

    def test_probabilities_sum_to_one(self):
        for qc in (bell_circuit(), ghz_circuit(3), plus_circuit()):
            state = StabilizerState(qc)
            assert sum(state.probabilities_dict().values()) == pytest.approx(1.0)
            assert state.probabilities().sum() == pytest.approx(1.0)

    def test_product_state_distribution(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.x(1)
        state = StabilizerState(qc)
        assert state.probabilities_dict() == {"01": 0.5, "11": 0.5}

    def test_decimals(self):
        state = StabilizerState(bell_circuit())
        assert state.probabilities_dict(decimals=3) == {"00": 0.5, "11": 0.5}
        rounded = state.probabilities_dict(decimals=0)
        assert all(isinstance(v, (int, float)) for v in rounded.values())

    def test_probabilities_dict_helper_direct(self):
        state = StabilizerState(bell_circuit())
        out = {}
        state._get_probabilities(range(2), ["X", "X"], 1.0, out)
        assert out == {"00": 0.5, "11": 0.5}

    def test_get_probabilities_dict_helper_direct(self):
        state = StabilizerState(bell_circuit())
        assert state._get_probabilities_dict() == {"00": 0.5, "11": 0.5}
        assert state._get_probabilities_dict(qargs=[0]) == {"0": 0.5, "1": 0.5}


class TestTargetedBitstringProbabilities:
    def test_consistency_with_full_distribution(self):
        state = StabilizerState(ghz_circuit(3))
        full = state.probabilities_dict()
        for bitstring in ("000", "001", "010", "100", "111", "101"):
            targeted = state.probabilities_dict_from_bitstring(bitstring)
            assert set(targeted) == {bitstring}
            assert targeted[bitstring] == pytest.approx(full.get(bitstring, 0.0))

    def test_bell_zero_and_one(self):
        state = StabilizerState(bell_circuit())
        assert state.probabilities_dict_from_bitstring("00") == {"00": 0.5}
        assert state.probabilities_dict_from_bitstring("11") == {"11": 0.5}
        assert state.probabilities_dict_from_bitstring("01")["01"] == pytest.approx(0.0)
        assert state.probabilities_dict_from_bitstring("10")["10"] == pytest.approx(0.0)

    def test_with_qargs(self):
        state = StabilizerState(ghz_circuit(3))
        assert state.probabilities_dict_from_bitstring("1", qargs=[0]) == {"1": 0.5}
        assert state.probabilities_dict_from_bitstring("0", qargs=[0]) == {"0": 0.5}

    def test_with_decimals(self):
        state = StabilizerState(bell_circuit())
        assert state.probabilities_dict_from_bitstring("00", decimals=2) == {"00": 0.5}

    def test_deterministic_state(self):
        state = StabilizerState(QuantumCircuit(2))
        assert state.probabilities_dict_from_bitstring("00") == {"00": 1.0}
        assert state.probabilities_dict_from_bitstring("11")["11"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# measurement / sampling / reset
# ---------------------------------------------------------------------------
class TestMeasurement:
    def test_measure_deterministic(self):
        state = StabilizerState(QuantumCircuit(2))
        outcome, post = state.measure()
        assert outcome == "00"
        assert isinstance(post, StabilizerState)
        assert post == state

    def test_measure_deterministic_one(self):
        state = StabilizerState(Pauli("X"))
        outcome, _ = state.measure()
        assert outcome == "1"

    def test_measure_qargs(self):
        qc = QuantumCircuit(2)
        qc.x(1)
        state = StabilizerState(qc)
        outcome, _ = state.measure([0])
        assert outcome == "0"
        outcome, _ = state.measure([1])
        assert outcome == "1"
        outcome, _ = state.measure([0, 1])
        assert outcome == "10"

    def test_measure_random_is_reproducible(self):
        qc = plus_circuit()
        first = StabilizerState(qc)
        second = StabilizerState(qc)
        first.seed(1234)
        second.seed(1234)
        assert first.measure()[0] == second.measure()[0]

    def test_bell_measure_correlated(self):
        state = StabilizerState(bell_circuit())
        state.seed(42)
        for _ in range(10):
            outcome, post = state.measure()
            assert outcome in ("00", "11")
            assert post.num_qubits == 2
            assert post.is_valid()

    def test_sample_memory(self):
        state = StabilizerState(bell_circuit())
        state.seed(7)
        memory = state.sample_memory(25)
        assert len(memory) == 25
        assert all(isinstance(item, str) for item in memory)
        assert set(memory).issubset({"00", "11"})
        # sampling must not mutate the original state
        assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_sample_memory_matches_seed(self):
        a = StabilizerState(bell_circuit())
        b = StabilizerState(bell_circuit())
        a.seed(99)
        b.seed(99)
        assert a.sample_memory(10) == b.sample_memory(10)

    def test_sample_memory_zero_shots(self):
        state = StabilizerState(bell_circuit())
        assert list(state.sample_memory(0)) == []

    def test_sample_memory_qargs(self):
        state = StabilizerState(ghz_circuit(3))
        state.seed(3)
        memory = state.sample_memory(8, qargs=[0])
        assert len(memory) == 8
        assert set(memory).issubset({"0", "1"})

    def test_reset_all_is_ground_state(self):
        state = StabilizerState(bell_circuit())
        reset = state.reset()
        assert reset.num_qubits == 2
        assert reset.probabilities_dict() == {"00": 1.0}
        assert reset.is_valid()
        # original unchanged
        assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_reset_empty_qargs_is_noop(self):
        state = StabilizerState(bell_circuit())
        state.seed(123)
        assert state.reset([]) == state

    def test_reset_subsystem(self):
        state = StabilizerState(bell_circuit())
        state.seed(11)
        reset = state.reset(qargs=[0])
        assert reset.num_qubits == 2
        assert reset.is_valid()
        assert reset.probabilities_dict([0]) == {"0": 1.0}

    def test_reset_superposition_subsystem(self):
        state = StabilizerState(plus_circuit())
        state.seed(5)
        reset = state.reset([0])
        assert reset.probabilities_dict() == {"0": 1.0}


# ---------------------------------------------------------------------------
# private helpers
# ---------------------------------------------------------------------------
class TestPrivateHelpers:
    def test_measure_and_update_deterministic(self):
        state = StabilizerState(QuantumCircuit(1))
        # deterministic outcome ignores the supplied random bit
        assert state._measure_and_update(0, 0) == 0
        assert state._measure_and_update(0, 1) == 0

    def test_measure_and_update_deterministic_excited(self):
        state = StabilizerState(Pauli("X"))
        assert state.probabilities_dict() == {"1": 1}
        assert state._measure_and_update(0, 0) == 1

    def test_measure_and_update_random_branch(self):
        state = StabilizerState(plus_circuit())
        outcome = state._measure_and_update(0, 1)
        assert outcome == 1
        # after collapse the measurement is deterministic and matches
        assert state.probabilities_dict() == {"1": 1}
        assert state._measure_and_update(0, 0) == 1

    def test_phase_exponent_range(self):
        for x1 in (0, 1):
            for z1 in (0, 1):
                for x2 in (0, 1):
                    for z2 in (0, 1):
                        phase = StabilizerState._phase_exponent(x1, z1, x2, z2)
                        assert phase in (0, 1, 3)
                        # independent check against Pauli multiplication
                        p1 = Pauli((np.array([z1]), np.array([x1])))
                        p2 = Pauli((np.array([z2]), np.array([x2])))
                        prod = p1.dot(p2)
                        assert prod.phase % 4 == phase

    def test_rowsum_identity_and_z(self):
        accum = Pauli("I")
        row = Pauli("Z")
        pauli, phase = StabilizerState._rowsum(accum, 0, row, 0)
        assert pauli.to_label() == "Z"
        assert phase == 0
        assert accum.x[0] == 0

    def test_rowsum_yy_gives_identity(self):
        accum = Pauli("Y")
        row = Pauli("Y")
        pauli, phase = StabilizerState._rowsum(accum, 0, row, 0)
        assert pauli.to_label() == "I"
        assert phase == 0

    def test_rowsum_anticommuting_raises(self):
        with pytest.raises(QiskitError):
            StabilizerState._rowsum(Pauli("X"), 0, Pauli("Z"), 0)

    def test_rowsum_deterministic_returns_pauli(self):
        state = StabilizerState(bell_circuit())
        clifford = state.clifford
        aux = Pauli("II")
        result = StabilizerState._rowsum_deterministic(clifford, aux, 0)
        assert isinstance(result, Pauli)
        assert result.num_qubits == 2
        assert result.phase in (0, 1)

    def test_rowsum_nondeterministic_updates_row(self):
        state = StabilizerState(bell_circuit())
        clifford = state.clifford
        n = clifford.num_qubits
        accum, row = 0, n
        expected_x = clifford.x[accum] ^ clifford.x[row]
        expected_z = clifford.z[accum] ^ clifford.z[row]
        StabilizerState._rowsum_nondeterministic(clifford, accum, row)
        assert np.array_equal(clifford.x[accum], expected_x)
        assert np.array_equal(clifford.z[accum], expected_z)
        assert clifford.phase[accum] in (0, 1)

    def test_rowsum_nondeterministic_preserves_state(self):
        # combining a destabilizer with a stabilizer must not change the state
        state = StabilizerState(bell_circuit())
        reference = StabilizerState(bell_circuit())
        n = state.clifford.num_qubits
        StabilizerState._rowsum_nondeterministic(state.clifford, 0, n)
        assert StabilizerState(state.clifford).equiv(reference)

    def test_measure_and_update_returns_int_like(self):
        state = StabilizerState(QuantumCircuit(1))
        outcome = state._measure_and_update(0, 0)
        assert int(outcome) == 0
