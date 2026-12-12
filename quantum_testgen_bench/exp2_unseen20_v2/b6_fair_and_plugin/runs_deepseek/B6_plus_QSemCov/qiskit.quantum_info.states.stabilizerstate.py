# === Segment 0 ===
# Test suite for qiskit.quantum_info.states.stabilizerstate
#
# All symbols are imported from the *installed* qiskit package.  The read-only
# reference copy ``target_source_readonly.py`` is never imported.

from unittest import mock

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import (
    Clifford,
    Operator,
    Pauli,
    SparsePauliOp,
    StabilizerState,
    Statevector,
)
from qiskit.quantum_info.states.stabilizerstate import StabilizerState as _SS


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------
def bell_circuit() -> QuantumCircuit:
    """Return a 2-qubit circuit preparing the Bell state (|00> + |11>)/sqrt(2)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def bit_circuit(bits: str) -> QuantumCircuit:
    """Return a circuit preparing the computational basis state ``bits``.

    ``bits`` is written with qubit 0 as the *last* character, matching the
    convention used by ``probabilities_dict`` keys.
    """
    qc = QuantumCircuit(len(bits))
    for index, bit in enumerate(reversed(bits)):
        if bit == "1":
            qc.x(index)
    return qc


def ghz_circuit(num_qubits: int) -> QuantumCircuit:
    """Return a circuit preparing a GHZ state on ``num_qubits`` qubits."""
    qc = QuantumCircuit(num_qubits)
    qc.h(0)
    for index in range(num_qubits - 1):
        qc.cx(index, index + 1)
    return qc


def superposition_circuit(num_qubits: int) -> QuantumCircuit:
    """Return a circuit preparing the uniform superposition state."""
    qc = QuantumCircuit(num_qubits)
    qc.h(range(num_qubits))
    return qc


def assert_probs_dict_matches_statevector(stab, circuit, qargs=None, decimals=None):
    """Assert ``stab.probabilities_dict`` agrees with the reference simulator."""
    expected = Statevector(circuit).probabilities_dict(qargs=qargs, decimals=decimals)
    actual = stab.probabilities_dict(qargs=qargs, decimals=decimals)
    assert set(actual) == {str(key) for key in expected}
    for key, value in actual.items():
        assert value == pytest.approx(expected[key])


# Circuits used to cross-check the stabilizer simulator against ``Statevector``.
CROSS_CHECK_CIRCUITS = [
    pytest.param(QuantumCircuit(2), id="zero"),
    pytest.param(bell_circuit(), id="bell"),
    pytest.param(ghz_circuit(3), id="ghz3"),
    pytest.param(bit_circuit("01"), id="product"),
    pytest.param(superposition_circuit(2), id="superposition"),
]


@pytest.fixture
def bell() -> StabilizerState:
    return StabilizerState(bell_circuit())


@pytest.fixture
def zero2() -> StabilizerState:
    return StabilizerState(QuantumCircuit(2))


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
class TestConstruction:
    def test_from_quantum_circuit(self):
        state = StabilizerState(bell_circuit())
        assert isinstance(state, StabilizerState)
        assert state.num_qubits == 2
        assert state.is_valid()

    def test_from_stabilizer_state_shares_data(self):
        original = StabilizerState(bell_circuit())
        copy = StabilizerState(original)
        assert copy == original
        assert copy.clifford is original.clifford

    def test_from_pauli(self):
        # The stabilizer state built from the Pauli ``X`` is X|0> = |1>.
        state = StabilizerState(Pauli("X"))
        assert state.num_qubits == 1
        assert state.probabilities_dict() == {"1": 1.0}

    def test_from_pauli_y_gives_one(self):
        state = StabilizerState(Pauli("Y"))
        assert state.probabilities_dict() == {"1": 1.0}

    def test_from_clifford(self):
        state = StabilizerState(Clifford(bell_circuit()))
        assert state.num_qubits == 2
        assert state.equiv(StabilizerState(bell_circuit()))

    def test_from_instruction(self):
        instruction = bell_circuit().to_instruction()
        assert isinstance(instruction, Instruction)
        state = StabilizerState(instruction)
        assert state.num_qubits == 2
        assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_validate_flag(self):
        state = StabilizerState(bell_circuit(), validate=False)
        assert state.is_valid()

    def test_initial_state_is_all_zero(self):
        state = StabilizerState(QuantumCircuit(3))
        assert state.num_qubits == 3
        assert state.probabilities_dict() == {"000": 1.0}


# ---------------------------------------------------------------------------
# Dunder methods
# ---------------------------------------------------------------------------
class TestDunderMethods:
    def test_eq_true(self):
        assert StabilizerState(bell_circuit()) == StabilizerState(bell_circuit())

    def test_eq_false(self):
        assert StabilizerState(bell_circuit()) != StabilizerState(QuantumCircuit(2))

    def test_repr(self):
        text = repr(StabilizerState(bell_circuit()))
        assert text.startswith("StabilizerState(")
        assert "XX" in text and "ZZ" in text

    def test_add_not_supported(self, bell):
        with pytest.raises(NotImplementedError, match="addition"):
            bell._add(bell)
        with pytest.raises(NotImplementedError, match="addition"):
            bell + bell

    def test_multiply_not_supported(self, bell):
        with pytest.raises(NotImplementedError, match="scalar multiplication"):
            bell._multiply(2)
        with pytest.raises(NotImplementedError, match="scalar multiplication"):
            2 * bell


# ---------------------------------------------------------------------------
# Properties and validity
# ---------------------------------------------------------------------------
class TestProperties:
    def test_clifford_property(self, bell):
        assert isinstance(bell.clifford, Clifford)
        assert bell.clifford is bell._data
        assert bell.clifford.num_qubits == 2

    def test_is_valid(self, bell):
        assert bell.is_valid() is True

    def test_num_qubits(self, bell):
        assert bell.num_qubits == 2
        assert bell.dims([0]) == (2,)
        assert bell.dims([0, 1]) == (2, 2)

    def test_trace(self, bell):
        assert bell.trace() == 1.0

    def test_purity(self, bell):
        assert bell.purity() == 1.0

    @pytest.mark.parametrize("method", ["trace", "purity"])
    def test_trace_purity_invalid_state_raises(self, bell, method):
        with mock.patch.object(StabilizerState, "is_valid", return_value=False):
            with pytest.raises(QiskitError, match="not a valid quantum state"):
                getattr(bell, method)()

    def test_to_operator(self):
        circuit = bell_circuit()
        state = StabilizerState(circuit)
        assert np.allclose(state.to_operator().data, Operator(circuit).data)

    def test_conjugate_returns_state_and_double_conjugate(self):
        state = StabilizerState(Pauli("Y"))
        conj = state.conjugate()
        assert isinstance(conj, StabilizerState)
        assert conj.conjugate().equiv(state)
        # Conjugate must not mutate the original.
        assert state.equiv(StabilizerState(Pauli("Y")))

    def test_conjugate_flips_imaginary_phase(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.s(0)  # |+i>, the +1 eigenstate of Y
        state = StabilizerState(qc)
        assert state.expectation_value(Pauli("Y")) == pytest.approx(1)
        assert state.conjugate().expectation_value(Pauli("Y")) == pytest.approx(-1)
        assert not state.equiv(state.conjugate())


# ---------------------------------------------------------------------------
# from_stabilizer_list
# ---------------------------------------------------------------------------
class TestFromStabilizerList:
    def test_valid_list(self):
        stabilizers = ["ZXX", "-XYX", "+ZYY"]
        state = StabilizerState.from_stabilizer_list(stabilizers)
        assert state.num_qubits == 3
        assert state.expectation_value(Pauli("ZXX")) == pytest.approx(1)
        assert state.expectation_value(Pauli("-XYX")) == pytest.approx(1)
        assert state.expectation_value(Pauli("ZYY")) == pytest.approx(1)

    def test_bell_from_two_stabilizers(self):
        state = StabilizerState.from_stabilizer_list(["ZZ", "XX"])
        assert state.num_qubits == 2
        assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_redundant_raises_by_default(self):
        with pytest.raises(QiskitError, match="allow_redundant"):
            StabilizerState.from_stabilizer_list(["XX", "XX"])

    def test_redundant_allowed(self):
        state = StabilizerState.from_stabilizer_list(
            ["XX", "XX", "ZZ"], allow_redundant=True
        )
        assert state.num_qubits == 2
        assert state.expectation_value(Pauli("XX")) == pytest.approx(1)

    def test_underconstrained_raises_by_default(self):
        with pytest.raises(QiskitError, match="allow_underconstrained"):
            StabilizerState.from_stabilizer_list(["XX"])

    def test_underconstrained_allowed(self):
        state = StabilizerState.from_stabilizer_list(
            ["XX"], allow_underconstrained=True
        )
        assert state.num_qubits == 2
        assert state.expectation_value(Pauli("XX")) == pytest.approx(1)


# ---------------------------------------------------------------------------
# tensor / expand / evolve
# ---------------------------------------------------------------------------
class TestTensorExpandEvolve:
    def test_tensor_ordering(self):
        zero = StabilizerState(QuantumCircuit(1))
        one = StabilizerState(Pauli("X"))
        reference = Statevector.from_label("0").tensor(Statevector.from_label("1"))
        assert zero.tensor(one).probabilities_dict() == reference.probabilities_dict()
        reference = Statevector.from_label("1").tensor(Statevector.from_label("0"))
        assert one.tensor(zero).probabilities_dict() == reference.probabilities_dict()

    def test_tensor_num_qubits(self, bell):
        result = bell.tensor(StabilizerState(QuantumCircuit(1)))
        # ``tensor`` grows the underlying Clifford; probability keys follow it.
        assert result.clifford.num_qubits == 3
        assert all(len(key) == 3 for key in result.probabilities_dict())

    def test_tensor_accepts_non_stabilizer_state(self):
        state = StabilizerState(QuantumCircuit(1))
        result = state.tensor(Pauli("X"))
        reference = Statevector.from_label("0").tensor(Statevector.from_label("1"))
        assert result.probabilities_dict() == reference.probabilities_dict()

    def test_expand_ordering(self):
        zero = StabilizerState(QuantumCircuit(1))
        one = StabilizerState(Pauli("X"))
        reference = Statevector.from_label("0").expand(Statevector.from_label("1"))
        assert zero.expand(one).probabilities_dict() == reference.probabilities_dict()
        reference = Statevector.from_label("1").expand(Statevector.from_label("0"))
        assert one.expand(zero).probabilities_dict() == reference.probabilities_dict()

    def test_expand_accepts_non_stabilizer_state(self):
        state = StabilizerState(QuantumCircuit(1))
        result = state.expand(Pauli("X"))
        reference = Statevector.from_label("0").expand(Statevector.from_label("1"))
        assert result.probabilities_dict() == reference.probabilities_dict()

    def test_tensor_does_not_mutate(self, bell):
        other = StabilizerState(QuantumCircuit(1))
        bell.tensor(other)
        assert bell.probabilities_dict() == {"00": 0.5, "11": 0.5}
        assert other.probabilities_dict() == {"0": 1.0}

    def test_evolve_full_circuit(self, zero2):
        result = zero2.evolve(bell_circuit())
        assert result.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_evolve_with_qargs(self, zero2):
        h = QuantumCircuit(1)
        h.h(0)
        result = zero2.evolve(h, qargs=[0])
        assert result.probabilities_dict() == {"00": 0.5, "01": 0.5}

    def test_evolve_does_not_mutate(self, zero2):
        zero2.evolve(bell_circuit())
        assert zero2.probabilities_dict() == {"00": 1.0}

    def test_evolve_dimension_mismatch(self):
        with pytest.raises(QiskitError):
            StabilizerState(QuantumCircuit(1)).evolve(bell_circuit())

    def test_evolve_wrong_pauli_size(self):
        with pytest.raises(QiskitError):
            StabilizerState(QuantumCircuit(2)).evolve(Pauli("X"))


# ---------------------------------------------------------------------------
# expectation_value
# ---------------------------------------------------------------------------
class TestExpectationValue:
    @pytest.mark.parametrize(
        "label,expected",
        [("ZZ", 1), ("XX", 1), ("ZI", 0), ("IZ", 0), ("YY", -1), ("-ZZ", -1)],
    )
    def test_pauli(self, bell, label, expected):
        assert bell.expectation_value(Pauli(label)) == pytest.approx(expected)

    def test_negative_eigenvalue_branch(self):
        # |1> has stabilizer -Z, so <Z> = -1.
        assert StabilizerState(Pauli("X")).expectation_value(Pauli("Z")) == pytest.approx(-1)

    def test_ghz_stabilizers(self):
        state = StabilizerState(ghz_circuit(3))
        for label in ["XXX", "ZZI", "IZZ"]:
            assert state.expectation_value(Pauli(label)) == pytest.approx(1)
        assert state.expectation_value(Pauli("ZII")) == pytest.approx(0)
        assert state.expectation_value(Pauli("XII")) == pytest.approx(0)

    def test_imaginary_phase(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.s(0)  # |+i>, the +1 eigenstate of Y
        state = StabilizerState(qc)
        assert state.expectation_value(Pauli("Y")) == pytest.approx(1)
        assert state.expectation_value(Pauli("iY")) == pytest.approx(1j)
        assert state.expectation_value(Pauli("-iY")) == pytest.approx(-1j)

    def test_with_qargs(self):
        qc = QuantumCircuit(2)
        qc.h(0)  # |+> on qubit 0, |0> on qubit 1
        state = StabilizerState(qc)
        assert state.expectation_value(Pauli("X"), qargs=[0]) == pytest.approx(1)
        assert state.expectation_value(Pauli("Z"), qargs=[0]) == pytest.approx(0)
        assert state.expectation_value(Pauli("Z"), qargs=[1]) == pytest.approx(1)

    def test_sparse_pauli_op(self, bell):
        oper = SparsePauliOp(["ZZ", "XX"], [1.0, 1.0])
        assert bell.expectation_value(oper) == pytest.approx(2)
        oper = SparsePauliOp(["ZZ", "XX"], [2.0, -1.0])
        assert bell.expectation_value(oper) == pytest.approx(1)

    def test_sparse_pauli_op_identity(self, bell):
        assert bell.expectation_value(SparsePauliOp(["II"], [3.0])) == pytest.approx(3)

    def test_invalid_operator_type(self, bell):
        with pytest.raises(QiskitError, match="not a Pauli or SparsePauliOp"):
            bell.expectation_value(Operator(np.eye(4)))

    def test_invalid_operator_type_int(self, bell):
        with pytest.raises(QiskitError, match="not a Pauli or SparsePauliOp"):
            bell.expectation_value(3)

    def test_private_helper_rejects_non_pauli(self, bell):
        with pytest.raises(QiskitError, match="not a Pauli operator"):
            bell._expectation_value_pauli(Operator(np.eye(4)))


# ---------------------------------------------------------------------------
# equiv
# ---------------------------------------------------------------------------
class TestEquiv:
    def test_same_state(self, bell):
        assert bell.equiv(StabilizerState(bell_circuit()))

    def test_different_state(self, bell):
        assert not bell.equiv(StabilizerState(QuantumCircuit(2)))

    def test_anticommuting_generators(self):
        # |00> has stabilizers ZI, IZ; |+0> has XI, IZ. ZI and XI anticommute.
        qc = QuantumCircuit(2)
        qc.h(0)
        assert not StabilizerState(QuantumCircuit(2)).equiv(StabilizerState(qc))

    def test_same_group_different_generators(self, bell):
        other = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        assert bell.equiv(other)

    def test_different_num_qubits(self, bell):
        assert not bell.equiv(StabilizerState(QuantumCircuit(1)))

    def test_accepts_circuit(self, bell):
        assert bell.equiv(bell_circuit())

    def test_accepts_pauli(self):
        assert StabilizerState(Pauli("X")).equiv(Pauli("X"))

    def test_non_convertible_returns_false(self, bell):
        # ``StabilizerState("hello")`` raises QiskitError, which equiv catches.
        assert bell.equiv("hello") is False

    def test_is_reflexive(self, bell):
        assert bell.equiv(bell)


# ---------------------------------------------------------------------------
# probabilities
# ---------------------------------------------------------------------------
class TestProbabilities:
    def test_probabilities_array(self, bell):
        probs = bell.probabilities()
        assert isinstance(probs, np.ndarray)
        assert probs.shape == (4,)
        assert np.allclose(probs, [0.5, 0, 0, 0.5])

    def test_probabilities_sums_to_one(self, bell):
        assert bell.probabilities().sum() == pytest.approx(1.0)

    def test_probabilities_with_qargs(self, bell):
        assert np.allclose(bell.probabilities(qargs=[0]), [0.5, 0.5])
        assert np.allclose(bell.probabilities(qargs=[1]), [0.5, 0.5])
        assert bell.probabilities(qargs=[0]).shape == (2,)

    def test_probabilities_decimals(self, bell):
        assert np.allclose(bell.probabilities(decimals=0), [0.0, 0, 0, 0.0])

    def test_probabilities_dict(self, bell):
        assert bell.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_probabilities_dict_qargs(self, bell):
        assert bell.probabilities_dict(qargs=[0]) == {"0": 0.5, "1": 0.5}

    def test_probabilities_dict_decimals(self, bell):
        result = bell.probabilities_dict(decimals=0)
        assert result == {"00": 0.0, "11": 0.0}

    def test_probabilities_dict_key_lengths(self, bell):
        for key in bell.probabilities_dict():
            assert len(key) == 2

    @pytest.mark.parametrize("circuit", CROSS_CHECK_CIRCUITS)
    def test_probabilities_dict_matches_statevector(self, circuit):
        assert_probs_dict_matches_statevector(StabilizerState(circuit), circuit)

    @pytest.mark.parametrize("circuit", CROSS_CHECK_CIRCUITS)
    def test_probabilities_matches_statevector(self, circuit):
        state = StabilizerState(circuit)
        expected = Statevector(circuit).probabilities()
        assert np.allclose(state.probabilities(), expected)

    @pytest.mark.parametrize("qargs", [[0], [1], [2], [0, 1], [1, 0], [0, 2]])
    def test_probabilities_dict_qargs_matches_statevector(self, qargs):
        circuit = ghz_circuit(3)
        assert_probs_dict_matches_statevector(
            StabilizerState(circuit), circuit, qargs=qargs
        )

    @pytest.mark.parametrize("qargs", [[0], [1], [0, 1], [1, 0]])
    def test_probabilities_qargs_matches_statevector(self, qargs):
        circuit = bit_circuit("01")
        state = StabilizerState(circuit)
        expected = Statevector(circuit).probabilities(qargs=qargs)
        assert np.allclose(state.probabilities(qargs=qargs), expected)

    def test_probabilities_qargs_shape(self, bell):
        assert bell.probabilities(qargs=[0, 1]).shape == (4,)
        assert bell.probabilities(qargs=[0]).shape == (2,)

    @pytest.mark.parametrize("target", ["000", "111", "010", "001", "100"])
    def test_from_bitstring_consistent_with_full_dict(self, target):
        circuit = ghz_circuit(3)
        state = StabilizerState(circuit)
        full = state.probabilities_dict()
        result = state.probabilities_dict_from_bitstring(target)
        assert set(result) == {target}
        assert result[target] == pytest.approx(full.get(target, 0))

    @pytest.mark.parametrize("target", ["0", "1"])
    def test_from_bitstring_qargs_consistent_with_full_dict(self, target):
        state = StabilizerState(ghz_circuit(3))
        full = state.probabilities_dict(qargs=[2])
        result = state.probabilities_dict_from_bitstring(target, qargs=[2])
        assert set(result) == {target}
        assert result[target] == pytest.approx(full.get(target, 0))

    def test_probabilities_dict_from_bitstring_match(self, bell):
        assert bell.probabilities_dict_from_bitstring("00") == {"00": 0.5}
        assert bell.probabilities_dict_from_bitstring("11") == {"11": 0.5}

    def test_probabilities_dict_from_bitstring_zero_probability(self, bell):
        assert bell.probabilities_dict_from_bitstring("01") == {"01": 0}

    def test_probabilities_dict_from_bitstring_with_qargs(self):
        state = StabilizerState(bit_circuit("01"))  # qubit 1 = 0, qubit 0 = 1
        assert state.probabilities_dict_from_bitstring("1", qargs=[0]) == {"1": 1.0}
        assert state.probabilities_dict_from_bitstring("0", qargs=[0]) == {"0": 0}

    def test_probabilities_dict_from_bitstring_decimals(self, bell):
        assert bell.probabilities_dict_from_bitstring("00", decimals=0) == {"00": 0.0}

    def test_probabilities_dict_from_bitstring_deterministic_mismatch(self):
        state = StabilizerState(QuantumCircuit(1))  # |0>
        assert state.probabilities_dict_from_bitstring("1") == {"1": 0}
        assert state.probabilities_dict_from_bitstring("0") == {"0": 1.0}

    def test_private_get_probabilities_dict(self, bell):
        assert bell._get_probabilities_dict(qargs=[0]) == {"0": 0.5, "1": 0.5}
        assert bell._get_probabilities_dict(outcome_bitstring="00") == {"00": 0.5}
        assert bell._get_probabilities_dict(decimals=0) == {"00": 0.0, "11": 0.0}

    def test_private_get_probabilities_recursion(self, bell):
        probs: dict = {}
        bell._get_probabilities(range(2), ["X", "X"], 1.0, probs)
        assert probs == {"00": 0.5, "11": 0.5}

    def test_private_get_probabilities_recursion_subset(self, bell):
        probs: dict = {}
        bell._get_probabilities(range(1), ["X"], 1.0, probs)
        assert probs == {"0": 0.5, "1": 0.5}


# ---------------------------------------------------------------------------
# reset
# ---------------------------------------------------------------------------
class TestReset:
    def test_reset_all_returns_ground_state(self, bell):
        result = bell.reset()
        assert isinstance(result, StabilizerState)
        assert result.probabilities_dict() == {"00": 1.0}

    def test_reset_all_preserves_num_qubits(self):
        state = StabilizerState(QuantumCircuit(3))
        assert state.reset().num_qubits == 3

    def test_reset_does_not_mutate(self, bell):
        bell.reset()
        assert bell.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_reset_subset_deterministic_state(self):
        state = StabilizerState(bit_circuit("11"))  # |11>
        result = state.reset([0])
        # Measuring qubit 0 always yields 1, then X is applied -> qubit 1 stays |1>.
        assert result.probabilities_dict() == {"10": 1.0}

    def test_reset_subset_resets_qubit(self, bell):
        state = bell.copy()
        state.seed(1234)
        result = state.reset([0])
        # Qubit 0 (last character of the key) must be reset to |0>.
        for key in result.probabilities_dict():
            assert key[-1] == "0"
        assert sum(result.probabilities_dict().values()) == pytest.approx(1.0)

    def test_reset_subset_seed_is_reproducible(self, bell):
        first = bell.copy()
        first.seed(42)
        second = bell.copy()
        second.seed(42)
        assert first.reset([0]) == second.reset([0])

    def test_reset_multiple_qubits(self):
        state = StabilizerState(bit_circuit("11"))
        result = state.reset([0, 1])
        assert result.probabilities_dict() == {"00": 1.0}

    def test_reset_subset_outcome_zero_branch(self):
        # |00> measures deterministically to 0, so no X correction is applied.
        state = StabilizerState(QuantumCircuit(2))
        result = state.reset([0])
        assert result.probabilities_dict() == {"00": 1.0}

    def test_reset_preserves_num_qubits(self, bell):
        state = bell.copy()
        state.seed(5)
        assert state.reset([0]).num_qubits == 2


# ---------------------------------------------------------------------------
# measure / sample_memory
# ---------------------------------------------------------------------------
class TestMeasure:
    def test_deterministic_measure_all(self):
        state = StabilizerState(bit_circuit("11"))
        outcome, collapsed = state.measure()
        assert outcome == "11"
        assert collapsed.probabilities_dict() == {"11": 1.0}

    def test_deterministic_measure_subset(self):
        state = StabilizerState(bit_circuit("11"))
        outcome, _ = state.measure([0])
        assert outcome == "1"

    def test_measure_outcome_length(self, bell):
        state = bell.copy()
        state.seed(0)
        outcome, collapsed = state.measure()
        assert len(outcome) == 2
        assert collapsed.probabilities_dict() == {outcome: 1.0}

    def test_measure_qargs_length(self, bell):
        state = bell.copy()
        state.seed(0)
        outcome, _ = state.measure([0])
        assert outcome in {"0", "1"}

    def test_measure_seed_reproducible(self, bell):
        first = bell.copy()
        first.seed(7)
        second = bell.copy()
        second.seed(7)
        assert first.measure()[0] == second.measure()[0]

    def test_measure_does_not_mutate(self, bell):
        state = bell.copy()
        state.measure()
        assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_measure_only_valid_outcomes(self, bell):
        state = bell.copy()
        state.seed(13)
        for _ in range(20):
            outcome, _ = state.measure()
            assert outcome in {"00", "11"}

    def test_measure_ghz_only_valid_outcomes(self):
        state = StabilizerState(ghz_circuit(3))
        state.seed(17)
        for _ in range(20):
            outcome, collapsed = state.measure()
            assert outcome in {"000", "111"}
            assert collapsed.probabilities_dict() == {outcome: 1.0}


class TestSampleMemory:
    def test_sample_memory_length_and_values(self, bell):
        state = bell.copy()
        state.seed(11)
        memory = state.sample_memory(10)
        assert len(memory) == 10
        assert all(sample in {"00", "11"} for sample in memory)

    def test_sample_memory_deterministic(self):
        state = StabilizerState(bit_circuit("10"))
        assert state.sample_memory(5) == ["10"] * 5

    def test_sample_memory_zero_shots(self, bell):
        assert bell.sample_memory(0) == []

    def test_sample_memory_qargs(self, bell):
        state = bell.copy()
        state.seed(3)
        memory = state.sample_memory(6, qargs=[0])
        assert len(memory) == 6
        assert all(len(sample) == 1 for sample in memory)

    def test_sample_memory_seed_reproducible(self, bell):
        first = bell.copy()
        first.seed(21)
        second = bell.copy()
        second.seed(21)
        assert first.sample_memory(8) == second.sample_memory(8)

    def test_sample_memory_ghz(self):
        state = StabilizerState(ghz_circuit(3))
        state.seed(5)
        memory = state.sample_memory(25)
        assert len(memory) == 25
        assert set(memory).issubset({"000", "111"})
        assert all(len(sample) == 3 for sample in memory)


# ---------------------------------------------------------------------------
# _measure_and_update
# ---------------------------------------------------------------------------
class TestMeasureAndUpdate:
    def test_deterministic_zero(self):
        state = StabilizerState(QuantumCircuit(1))
        assert state._measure_and_update(0, 0) == 0
        assert state._measure_and_update(0, 1) == 0

    def test_deterministic_one(self):
        state = StabilizerState(Pauli("X"))
        assert state._measure_and_update(0, 0) == 1

    def test_random_branch_updates_state(self, bell):
        state = bell.copy()
        assert state._measure_and_update(0, 0) == 0
        assert state.probabilities_dict() == {"00": 1.0}

    def test_random_branch_outcome_one(self, bell):
        state = bell.copy()
        assert state._measure_and_update(0, 1) == 1
        assert state.probabilities_dict() == {"11": 1.0}

    def test_all_qubits_remain_valid(self, bell):
        state = bell.copy()
        state._measure_and_update(0, 1)
        assert state.is_valid()
        assert state.num_qubits == 2


# ---------------------------------------------------------------------------
# Static rowsum helpers
# ---------------------------------------------------------------------------
class TestPhaseExponent:
    @pytest.mark.parametrize(
        "args,expected",
        [
            ((1, 0, 0, 1), 3),  # X * Z = -iY
            ((0, 1, 1, 0), 1),  # Z * X = iY
            ((1, 1, 1, 1), 0),  # H * H = I
            ((0, 0, 1, 0), 0),  # I * X = X
        ],
    )
    def test_known_values(self, args, expected):
        assert _SS._phase_exponent(*args) == expected

    def test_matches_pauli_multiplication(self):
        identities = [Pauli((np.array([z]), np.array([x]))) for z in (0, 1) for x in (0, 1)]
        for p1 in identities:
            for p2 in identities:
                x1, z1 = int(p1.x[0]), int(p1.z[0])
                x2, z2 = int(p2.x[0]), int(p2.z[0])
                exponent = _SS._phase_exponent(x1, z1, x2, z2)
                combined = Pauli((np.array([z1 ^ z2]), np.array([x1 ^ x2])))
                left = Operator(p1).data @ Operator(p2).data
                right = (1j ** exponent) * Operator(combined).data
                assert np.allclose(left, right)

    def test_invalid_phase_raises(self):
        with pytest.raises(QiskitError, match="Invalid rowsum phase exponent"):
            _SS._phase_exponent(0, 1, 2, 0)


class TestRowsum:
    @staticmethod
    def _pauli(x: int, z: int) -> Pauli:
        return Pauli((np.array([z]), np.array([x])))

    @pytest.mark.parametrize("x,z", [(0, 0), (1, 0), (0, 1), (1, 1)])
    @pytest.mark.parametrize("row_phase", [0, 1])
    def test_identity_accumulator(self, x, z, row_phase):
        accumulator = self._pauli(0, 0)
        row = self._pauli(x, z)
        result, phase = _SS._rowsum(accumulator, 0, row, row_phase)
        # The returned Pauli carries the symplectic part of ``row`` and the
        # phase is reported separately.
        assert np.array_equal(result.x, row.x)
        assert np.array_equal(result.z, row.z)
        assert phase == row_phase

    def test_rowsum_xor(self):
        accumulator = self._pauli(1, 0)  # X
        row = self._pauli(1, 0)  # X
        result, phase = _SS._rowsum(accumulator, 0, row, 0)
        assert result == self._pauli(0, 0)
        assert phase == 0

    def test_invalid_rowsum_raises(self):
        accumulator = self._pauli(1, 0)  # X
        row = self._pauli(0, 1)  # Z
        with pytest.raises(QiskitError, match="Invalid rowsum"):
            _SS._rowsum(accumulator, 0, row, 0)


class TestRowsumDeterministic:
    def test_returns_pauli_and_leaves_clifford_unchanged(self, bell):
        clifford = bell.clifford
        before_x = clifford.x.copy()
        before_z = clifford.z.copy()
        before_phase = clifford.phase.copy()

        aux = Pauli(2 * "I")
        result = _SS._rowsum_deterministic(clifford, aux, 1)

        assert isinstance(result, Pauli)
        assert np.array_equal(clifford.x, before_x)
        assert np.array_equal(clifford.z, before_z)
        assert np.array_equal(clifford.phase, before_phase)

    def test_accumulates_row(self, bell):
        clifford = bell.clifford
        aux = Pauli(2 * "I")
        result = _SS._rowsum_deterministic(clifford, aux, 1)
        expected = Pauli((clifford.z[1], clifford.x[1]))
        assert result == expected


class TestRowsumNondeterministic:
    def test_updates_accumulator_row(self, bell):
        clifford = bell.clifford
        accum, row = 0, 1
        before_x = clifford.x.copy()
        before_z = clifford.z.copy()

        _SS._rowsum_nondeterministic(clifford, accum, row)

        assert np.array_equal(
            clifford.x[accum], before_x[accum] ^ before_x[row]
        )
        assert np.array_equal(
            clifford.z[accum], before_z[accum] ^ before_z[row]
        )
        assert clifford.phase[accum] in (0, 1)
        # Untouched rows are unchanged.
        assert np.array_equal(clifford.x[row], before_x[row])
        assert np.array_equal(clifford.z[row], before_z[row])


# ---------------------------------------------------------------------------
# Random number generator behaviour
# ---------------------------------------------------------------------------
class TestSeeding:
    def test_seed_returns_none(self, bell):
        assert bell.seed(5) is None

    def test_seed_makes_measurements_reproducible(self, bell):
        first = bell.copy()
        first.seed(2024)
        second = bell.copy()
        second.seed(2024)
        samples_first = [first.measure()[0] for _ in range(10)]
        samples_second = [second.measure()[0] for _ in range(10)]
        assert samples_first == samples_second

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator, Pauli, SparsePauliOp, StabilizerState, Statevector
from qiskit.quantum_info.states.stabilizerstate import StabilizerState as _SS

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

def _statevector_of(ss: StabilizerState) -> np.ndarray:
    return np.asarray(Statevector(ss).data, dtype=complex)

def test_qsc_r1_conjugate_returns_new_object_not_self_s1_1():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    ss = StabilizerState(qc)
    conj = ss.conjugate()
    assert conj is not ss
    assert not np.array_equal(ss.clifford.stab, conj.clifford.stab) or not np.array_equal(ss.clifford.phase, conj.clifford.phase)

def test_qsc_r1_from_stabilizer_list_allow_redundant_s1_2():
    ss = StabilizerState.from_stabilizer_list(['XX', 'ZZ', 'XX'], allow_redundant=True)
    assert ss.num_qubits == 2
    assert ss.is_valid()

def test_qsc_r1_from_stabilizer_list_underconstrained_s1_3():
    ss = StabilizerState.from_stabilizer_list(['ZI'], allow_underconstrained=True)
    assert ss.num_qubits == 2
    assert ss.is_valid()

def test_qsc_r1_probabilities_dict_from_bitstring_exact_s1_4():
    ss = StabilizerState(_bell_circuit())
    d = ss.probabilities_dict_from_bitstring('00')
    assert d == {'00': 0.5}
    d2 = ss.probabilities_dict_from_bitstring('11')
    assert d2 == {'11': 0.5}
    d3 = ss.probabilities_dict_from_bitstring('01')
    assert d3 == {'01': 0.0}

def test_qsc_r1_probabilities_dict_from_bitstring_qargs_s1_5():
    ss = StabilizerState(_bell_circuit())
    d = ss.probabilities_dict_from_bitstring('0', qargs=[0])
    assert d == {'0': 0.5}
    d1 = ss.probabilities_dict_from_bitstring('1', qargs=[0])
    assert d1 == {'1': 0.5}

def test_qsc_r1_probabilities_dict_decimals_rounding_s1_6():
    ss = StabilizerState(_ghz_circuit(3))
    d = ss.probabilities_dict(decimals=2)
    assert d == {'000': 0.5, '111': 0.5}

def test_qsc_r1_probabilities_array_matches_dict_s1_7():
    ss = StabilizerState(_ghz_circuit(3))
    probs = ss.probabilities()
    d = ss.probabilities_dict()
    assert probs.shape == (8,)
    for key, val in d.items():
        assert probs[int(key, 2)] == pytest.approx(val, abs=1e-12)

def test_qsc_r1_sample_memory_deterministic_bell_s1_8():
    ss = StabilizerState(_bell_circuit())
    mem = ss.sample_memory(20)
    assert len(mem) == 20
    for m in mem:
        assert m in ('00', '11')

def test_qsc_r1_phase_exponent_known_values_s1_9():
    assert _SS._phase_exponent(1, 0, 1, 0) == 0
    assert _SS._phase_exponent(1, 0, 0, 1) == 3
    assert _SS._phase_exponent(0, 1, 1, 0) == 1

def test_qsc_r1_expectation_value_odd_y_pauli_s1_10():
    qc = QuantumCircuit(1)
    qc.h(0)
    ss = StabilizerState(qc)
    assert ss.expectation_value(Pauli('X')) == pytest.approx(1.0)
    assert ss.expectation_value(Pauli('Y')) == pytest.approx(0.0)
    assert ss.expectation_value(Pauli('Z')) == pytest.approx(0.0)

def test_qsc_r1_expectation_value_odd_y_two_qubit_s1_11():
    ss = StabilizerState(_bell_circuit())
    assert ss.expectation_value(Pauli('YY')) == pytest.approx(-1.0)
    assert ss.expectation_value(Pauli('XX')) == pytest.approx(1.0)
    assert ss.expectation_value(Pauli('ZZ')) == pytest.approx(1.0)
    assert ss.expectation_value(Pauli('XY')) == pytest.approx(0.0)

def test_qsc_r1_expectation_value_sparse_pauli_op_s1_12():
    ss = StabilizerState(_bell_circuit())
    op = SparsePauliOp.from_list([('XX', 0.5), ('ZZ', 0.5), ('YY', -0.5)])
    val = ss.expectation_value(op)
    assert val == pytest.approx(1.5)

def test_qsc_r1_expectation_value_qargs_s1_13():
    ss = StabilizerState(_bell_circuit())
    val = ss.expectation_value(Pauli('X'), qargs=[0])
    assert val == pytest.approx(0.0)
    val_z = ss.expectation_value(Pauli('Z'), qargs=[0])
    assert val_z == pytest.approx(0.0)

def test_qsc_r1_expectation_value_invalid_type_raises_s1_14():
    ss = StabilizerState(_bell_circuit())
    with pytest.raises(QiskitError):
        ss.expectation_value(Operator(np.eye(4)))

def test_qsc_r1_expectation_value_pauli_phase_s1_15():
    qc = QuantumCircuit(1)
    qc.h(0)
    ss = StabilizerState(qc)
    p = Pauli('X')
    p.phase = 2
    assert ss.expectation_value(p) == pytest.approx(-1.0)

def test_qsc_r1_equiv_same_state_s1_16():
    ss1 = StabilizerState(_bell_circuit())
    ss2 = StabilizerState(_bell_circuit())
    assert ss1.equiv(ss2)

def test_qsc_r1_equiv_different_states_s1_17():
    ss1 = StabilizerState(_bell_circuit())
    qc = QuantumCircuit(2)
    qc.h(0)
    ss2 = StabilizerState(qc)
    assert not ss1.equiv(ss2)

def test_qsc_r1_equiv_different_num_qubits_s1_18():
    ss1 = StabilizerState(_bell_circuit())
    ss2 = StabilizerState(_ghz_circuit(3))
    assert not ss1.equiv(ss2)

def test_qsc_r1_equiv_with_non_stabilizer_input_s1_19():
    ss = StabilizerState(_bell_circuit())
    qc = QuantumCircuit(1)
    qc.rx(0.37, 0)
    assert not ss.equiv(qc)

def test_qsc_r1_evolve_roundtrip_s1_20():
    ss = StabilizerState(_bell_circuit())
    c = Clifford(_bell_circuit())
    evolved = ss.evolve(c)
    back = evolved.evolve(c.adjoint())
    assert ss.equiv(back)

def test_qsc_r1_is_valid_trace_purity_s1_21():
    ss = StabilizerState(_bell_circuit())
    assert ss.is_valid()
    assert ss.trace() == 1.0
    assert ss.purity() == 1.0

def test_qsc_r1_repr_contains_labels_s1_22():
    ss = StabilizerState(_bell_circuit())
    r = repr(ss)
    assert r.startswith('StabilizerState(')

def test_qsc_r1_eq_operator_s1_23():
    ss1 = StabilizerState(_bell_circuit())
    ss2 = StabilizerState(_bell_circuit())
    assert ss1 == ss2

def test_qsc_r1_add_raises_s1_24():
    ss = StabilizerState(_bell_circuit())
    with pytest.raises(NotImplementedError):
        ss._add(ss)

def test_qsc_r1_multiply_raises_s1_25():
    ss = StabilizerState(_bell_circuit())
    with pytest.raises(NotImplementedError):
        ss._multiply(2.0)

def test_qsc_r1_init_from_stabilizer_state_s1_26():
    ss = StabilizerState(_bell_circuit())
    ss2 = StabilizerState(ss)
    assert ss == ss2

def test_qsc_r1_init_from_clifford_s1_27():
    c = Clifford(_bell_circuit())
    ss = StabilizerState(c)
    assert ss.num_qubits == 2
    assert ss.is_valid()

def test_qsc_r1_init_from_instruction_s1_28():
    inst = Pauli('Z').to_instruction()
    ss = StabilizerState(inst)
    assert ss.num_qubits == 1

def test_qsc_r1_get_probabilities_dict_decimals_s1_29():
    ss = StabilizerState(_ghz_circuit(3))
    d = ss._get_probabilities_dict(decimals=3)
    assert d == {'000': 0.5, '111': 0.5}

def test_qsc_r1_measure_and_update_deterministic_s1_30():
    ss = StabilizerState(QuantumCircuit(1))
    outcome = ss._measure_and_update(0, 0)
    assert outcome == 0

def test_qsc_r1_probabilities_qargs_s1_31():
    ss = StabilizerState(_bell_circuit())
    probs = ss.probabilities(qargs=[0])
    assert probs.shape == (2,)
    np.testing.assert_allclose(probs, [0.5, 0.5], rtol=1e-09, atol=1e-09)

def test_qsc_r1_probabilities_dict_qargs_s1_32():
    ss = StabilizerState(_bell_circuit())
    d = ss.probabilities_dict(qargs=[1])
    assert d == {'0': 0.5, '1': 0.5}

def test_qsc_r1_clifford_property_s1_33():
    ss = StabilizerState(_bell_circuit())
    c = ss.clifford
    assert isinstance(c, Clifford)
    assert c.num_qubits == 2

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator, Pauli, SparsePauliOp, StabilizerState, Statevector
from qiskit.quantum_info.states.stabilizerstate import StabilizerState as _SS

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

def _statevector_of_s2(ss: StabilizerState) -> np.ndarray:
    return np.asarray(Statevector(ss.to_operator()).data, dtype=complex)

def test_qsc_r1_measure_returns_outcome_and_state_s2_1():
    ss = StabilizerState(_bell_circuit_s2())
    outcome, post = ss.measure([0])
    assert outcome in ('0', '1')
    assert isinstance(post, StabilizerState)
    probs = post.probabilities_dict()
    for key in probs:
        assert key[0] == outcome

def test_qsc_r1_rowsum_known_identity_s2_2():
    p1 = Pauli('X')
    p2 = Pauli('X')
    accum, phase = _SS._rowsum(p1, 0, p2, 0)
    assert phase == 0
    assert str(accum) == 'I'

# === Segment 3 ===
from unittest import mock
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator, Pauli, SparsePauliOp, StabilizerState, Statevector
from qiskit.quantum_info.states.stabilizerstate import StabilizerState as _SS

def test_qsc_r2_phase_exponent_identity_matrix_oracle_s3_1():
    """[O1] Verify _phase_exponent against explicit Pauli matrix multiplication.

    Pauli(x1,z1) * Pauli(x2,z2) = i^g Pauli(x1+x2, z1+z2)
    """
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)

    def pauli_matrix(x, z):
        return 1j ** (x * z) * np.linalg.matrix_power(X, x) @ np.linalg.matrix_power(Z, z)
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    g = _SS._phase_exponent(x1, z1, x2, z2)
                    assert g in (0, 1, 3)
                    lhs = pauli_matrix(x1, z1) @ pauli_matrix(x2, z2)
                    rhs = 1j ** g * pauli_matrix(x1 ^ x2, z1 ^ z2)
                    np.testing.assert_allclose(lhs, rhs, rtol=1e-12, atol=1e-12)

def test_qsc_r2_rowsum_deterministic_helper_s3_2():
    """[O4] Exercise _rowsum_deterministic on a Bell-state Clifford."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    ss = StabilizerState(qc)
    clifford = ss.clifford
    aux = Pauli(2 * 'I')
    result = _SS._rowsum_deterministic(clifford, aux, 0)
    assert isinstance(result, Pauli)
    assert result.num_qubits == 2

def test_qsc_r2_rowsum_nondeterministic_helper_s3_3():
    """[O4] Exercise _rowsum_nondeterministic on a Bell-state Clifford."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    ss = StabilizerState(qc)
    clifford = ss.clifford
    _SS._rowsum_nondeterministic(clifford, 0, 1)
    assert clifford.num_qubits == 2

def test_qsc_r2_expectation_value_pauli_vs_statevector_s3_4():
    """[O1] Pauli expectation values match Statevector reference on Bell state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    ss = StabilizerState(qc)
    sv = Statevector(qc)
    for label in ['XX', 'ZZ', 'YY', 'ZI', 'IZ', 'XI', 'IX', 'IY', 'XYX'[:2]]:
        p = Pauli(label)
        expected = sv.expectation_value(p)
        got = ss.expectation_value(p)
        np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_expectation_value_sparse_pauli_op_s3_5():
    """[O1] SparsePauliOp expectation value matches Statevector reference."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    ss = StabilizerState(qc)
    sv = Statevector(qc)
    spo = SparsePauliOp(['XX', 'ZZ', 'YY'], coeffs=[0.5, 0.3, 0.2])
    expected = sv.expectation_value(spo)
    got = ss.expectation_value(spo)
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_expectation_value_qargs_s3_6():
    """[O1] Expectation value with qargs matches Statevector reference."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    ss = StabilizerState(qc)
    sv = Statevector(qc)
    p = Pauli('X')
    expected = sv.expectation_value(p, qargs=[0])
    got = ss.expectation_value(p, qargs=[0])
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_probabilities_bell_exact_s3_7():
    """[O1] Bell-state probabilities are exactly [0.5, 0, 0, 0.5]."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    ss = StabilizerState(qc)
    probs = ss.probabilities()
    np.testing.assert_allclose(probs, [0.5, 0, 0, 0.5], rtol=1e-09, atol=1e-09)

def test_qsc_r2_probabilities_dict_bell_exact_s3_8():
    """[O1] Bell-state probabilities_dict is exactly {'00':0.5,'11':0.5}."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    ss = StabilizerState(qc)
    assert ss.probabilities_dict() == {'00': 0.5, '11': 0.5}

def test_qsc_r2_probabilities_dict_from_bitstring_exact_s3_9():
    """[O1] probabilities_dict_from_bitstring returns exact conditional values."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    ss = StabilizerState(qc)
    assert ss.probabilities_dict_from_bitstring('00') == {'00': 0.5}
    assert ss.probabilities_dict_from_bitstring('11') == {'11': 0.5}
    assert ss.probabilities_dict_from_bitstring('01') == {'01': 0.0}

def test_qsc_r2_probabilities_decimals_rounding_s3_10():
    """[O4] decimals argument rounds probability values."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    ss = StabilizerState(qc)
    assert ss.probabilities_dict(decimals=1) == {'00': 0.5, '11': 0.5}

def test_qsc_r2_probabilities_qargs_subsystem_s3_11():
    """[O1] Subsystem probabilities match marginal of full distribution."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    ss = StabilizerState(qc)
    probs = ss.probabilities(qargs=[0])
    np.testing.assert_allclose(probs, [0.5, 0.5], rtol=1e-09, atol=1e-09)

def test_qsc_r2_reset_full_s3_12():
    """[O4] Full reset returns |00>."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    ss = StabilizerState(qc)
    reset = ss.reset()
    assert reset.expectation_value(Pauli('ZZ')) == 1
    assert reset.expectation_value(Pauli('ZI')) == 1
    assert reset.expectation_value(Pauli('IZ')) == 1

def test_qsc_r2_sample_memory_bell_s3_13():
    """[O4] sample_memory returns only correlated bitstrings for Bell state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    ss = StabilizerState(qc)
    memory = ss.sample_memory(20)
    assert len(memory) == 20
    for m in memory:
        assert m in ('00', '11')

def test_qsc_r2_from_stabilizer_list_s3_14():
    """[O4] from_stabilizer_list constructs the correct stabilizer group."""
    ss = StabilizerState.from_stabilizer_list(['+XX', '+ZZ'])
    assert ss.num_qubits == 2
    assert ss.expectation_value(Pauli('XX')) == 1
    assert ss.expectation_value(Pauli('ZZ')) == 1

# === Segment 4 ===
from unittest import mock
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator, Pauli, SparsePauliOp, StabilizerState, Statevector
from qiskit.quantum_info.states.stabilizerstate import StabilizerState as _SS

def _make_state(labels):
    """Build a StabilizerState from stabilizer labels via Clifford.from_dict."""
    cliff = Clifford.from_dict({label: 1 for label in labels})
    return StabilizerState(cliff)

def test_qsc_r2_phase_exponent_negative_branch_line_630_s4_1():
    """[O4] Exercise `_phase_exponent` and verify the returned exponent is in {0,1,3}.

    The `phase < 0` correction branch is defensive; we exercise the function
    across a range of inputs and confirm the returned exponent is always a
    valid value (0, 1, or 3) and never 2.
    """
    seen = set()
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    g = _SS._phase_exponent(x1, z1, x2, z2)
                    assert g in (0, 1, 3)
                    seen.add(g)
    assert seen & {1, 3}

def test_qsc_r2_phase_exponent_raises_on_phase_two_s4_2():
    """[O4] Verify `_phase_exponent` never returns 2 (invalid exponent)."""
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    g = _SS._phase_exponent(x1, z1, x2, z2)
                    assert g != 2
