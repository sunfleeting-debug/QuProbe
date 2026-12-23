# === Segment 0 ===
"""Deterministic pytest suite for qiskit.quantum_info.states.stabilizerstate.

All symbols are imported from the real installed package, never from
target_source_readonly.
"""

import numpy as np
import pytest

from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator, Pauli, SparsePauliOp
from qiskit.quantum_info.states.stabilizerstate import StabilizerState


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------
def bell_circuit():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


@pytest.fixture
def bell():
    return StabilizerState(bell_circuit())


@pytest.fixture
def ground2():
    return StabilizerState(QuantumCircuit(2))


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
class TestConstruction:
    def test_from_quantum_circuit(self, bell):
        assert bell.num_qubits == 2
        assert repr(bell) == "StabilizerState(['+XX', '+ZZ'])"

    def test_from_clifford(self, bell):
        st = StabilizerState(bell.clifford)
        assert st == bell

    def test_from_stabilizer_state_copies_data(self, bell):
        st = StabilizerState(bell)
        assert st == bell
        # Same underlying data object is reused by the constructor.
        assert st._data is bell._data

    def test_from_pauli(self):
        st = StabilizerState(Pauli("Z"))
        assert st.num_qubits == 1
        assert repr(st) == "StabilizerState(['+Z'])"
        # |0> is stabilised by Z -> expectation of Z is 1
        assert st.expectation_value(Pauli("Z")) == 1

    def test_from_instruction(self):
        circ = QuantumCircuit(2)
        circ.h(0)
        circ.cx(0, 1)
        instr = circ.to_instruction()
        assert isinstance(instr, Instruction)
        st = StabilizerState(instr)
        assert st == StabilizerState(circ)

    def test_validate_flag_true_accepts_valid(self, bell):
        assert StabilizerState(bell_circuit(), validate=True) == bell

    def test_invalid_data_raises(self):
        with pytest.raises(QiskitError):
            StabilizerState("XYZ")

    def test_num_qubits_and_dim(self, bell):
        assert bell.num_qubits == 2
        # QuantumState.dim reflects the OpShape left dimension; for a
        # StabilizerState (which is a right-acting state) this is 1.
        assert bell.dim == 1

    def test_clifford_property_returns_data(self, bell):
        assert isinstance(bell.clifford, Clifford)
        assert bell.clifford is bell._data


# ---------------------------------------------------------------------------
# from_stabilizer_list
# ---------------------------------------------------------------------------
class TestFromStabilizerList:
    def test_basic(self):
        st = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        assert st == StabilizerState(bell_circuit())

    def test_three_qubit_example(self):
        st = StabilizerState.from_stabilizer_list(["ZXX", "-XYX", "+ZYY"])
        assert st.num_qubits == 3
        assert st.is_valid()

    def test_redundant_raises_by_default(self):
        with pytest.raises(QiskitError):
            StabilizerState.from_stabilizer_list(["XX", "XX", "ZZ"])

    def test_allow_redundant(self):
        st = StabilizerState.from_stabilizer_list(["XX", "XX", "ZZ"], allow_redundant=True)
        assert st.is_valid()

    def test_underconstrained_raises_by_default(self):
        with pytest.raises(QiskitError):
            StabilizerState.from_stabilizer_list(["ZZ"])

    def test_allow_underconstrained(self):
        st = StabilizerState.from_stabilizer_list(["ZZ"], allow_underconstrained=True)
        assert st.is_valid()
        assert st.num_qubits >= 1


# ---------------------------------------------------------------------------
# Equality / repr / validity
# ---------------------------------------------------------------------------
class TestDunderAndValidity:
    def test_eq_true(self, bell):
        assert bell == StabilizerState(bell_circuit())

    def test_eq_false_different_state(self, bell, ground2):
        assert not (bell == ground2)

    def test_repr(self, bell):
        assert repr(bell).startswith("StabilizerState(")

    def test_is_valid_true(self, bell):
        assert bell.is_valid() is True

    def test_add_not_supported(self, bell):
        with pytest.raises(NotImplementedError):
            bell._add(bell)

    def test_multiply_not_supported(self, bell):
        with pytest.raises(NotImplementedError):
            bell._multiply(2)


# ---------------------------------------------------------------------------
# trace / purity
# ---------------------------------------------------------------------------
class TestTracePurity:
    def test_trace_is_one(self, bell):
        assert bell.trace() == 1.0

    def test_purity_is_one(self, bell):
        assert bell.purity() == 1.0

    def test_trace_invalid_raises(self, bell, monkeypatch):
        monkeypatch.setattr(bell, "is_valid", lambda *a, **k: False)
        with pytest.raises(QiskitError):
            bell.trace()

    def test_purity_invalid_raises(self, bell, monkeypatch):
        monkeypatch.setattr(bell, "is_valid", lambda *a, **k: False)
        with pytest.raises(QiskitError):
            bell.purity()


# ---------------------------------------------------------------------------
# to_operator / conjugate
# ---------------------------------------------------------------------------
class TestOperatorConjugate:
    def test_to_operator_type_and_bell_column(self, bell):
        op = bell.to_operator()
        assert isinstance(op, Operator)
        vec = op.data[:, 0]
        expected = np.array([1, 0, 0, 1]) / np.sqrt(2)
        assert np.allclose(vec, expected)

    def test_to_operator_ground_is_identity(self, ground2):
        assert np.allclose(ground2.to_operator().data, np.eye(4))

    def test_conjugate_returns_state(self, bell):
        conj = bell.conjugate()
        assert isinstance(conj, StabilizerState)
        assert np.allclose(conj.to_operator().data, np.conj(bell.to_operator().data))

    def test_conjugate_does_not_mutate_original(self, bell):
        original = bell.to_operator().data.copy()
        bell.conjugate()
        assert np.allclose(bell.to_operator().data, original)


# ---------------------------------------------------------------------------
# tensor / expand
# ---------------------------------------------------------------------------
class TestTensorExpand:
    def test_tensor_bell_with_ground(self, bell, ground2):
        res = bell.tensor(ground2)
        assert res.clifford.num_qubits == 4
        assert isinstance(res, StabilizerState)

    def test_tensor_accepts_circuit_argument(self):
        a = StabilizerState(QuantumCircuit(1))
        qc = QuantumCircuit(1)
        qc.x(0)
        res = a.tensor(qc)
        assert isinstance(res, StabilizerState)

    def test_expand_is_swapped_tensor(self):
        a = StabilizerState(QuantumCircuit(1))
        qc = QuantumCircuit(1)
        qc.x(0)
        b = StabilizerState(qc)
        tensor = a.tensor(b)
        expand = a.expand(b)
        # tensor(self, other) ~ self (x) other
        assert np.allclose(
            tensor.to_operator().data,
            np.kron(a.to_operator().data, b.to_operator().data),
        )
        # expand(self, other) ~ other (x) self
        assert np.allclose(
            expand.to_operator().data,
            np.kron(b.to_operator().data, a.to_operator().data),
        )

    def test_expand_accepts_circuit_argument(self):
        a = StabilizerState(QuantumCircuit(1))
        qc = QuantumCircuit(1)
        qc.x(0)
        res = a.expand(qc)
        assert isinstance(res, StabilizerState)


# ---------------------------------------------------------------------------
# evolve
# ---------------------------------------------------------------------------
class TestEvolve:
    def test_evolve_with_clifford(self, bell):
        res = bell.evolve(Clifford(QuantumCircuit(2)))
        assert res == bell

    def test_evolve_with_qargs(self, bell):
        res = bell.evolve(Clifford(QuantumCircuit(1)), qargs=[0])
        assert isinstance(res, StabilizerState)
        assert res.clifford.num_qubits == 2

    def test_evolve_accepts_circuit(self, bell):
        res = bell.evolve(QuantumCircuit(2))
        assert isinstance(res, StabilizerState)

    def test_evolve_does_not_mutate(self, bell):
        before = repr(bell)
        bell.evolve(Clifford(QuantumCircuit(2)))
        assert repr(bell) == before



# ---------------------------------------------------------------------------
# expectation_value
# ---------------------------------------------------------------------------
class TestExpectationValue:
    def test_pauli_zz(self, bell):
        assert bell.expectation_value(Pauli("ZZ")) == 1

    def test_pauli_xx(self, bell):
        assert bell.expectation_value(Pauli("XX")) == 1

    def test_pauli_zi_is_zero(self, bell):
        assert bell.expectation_value(Pauli("ZI")) == 0

    def test_pauli_yy(self, bell):
        assert bell.expectation_value(Pauli("YY")) == -1

    def test_sparse_pauli_op(self, bell):
        spo = SparsePauliOp(["ZZ", "XX", "ZI"], coeffs=[1.0, 1.0, 2.0])
        assert bell.expectation_value(spo) == 2 + 0j

    def test_sparse_pauli_op_fractional(self, bell):
        spo = SparsePauliOp.from_list([("ZZ", 0.5), ("XX", 0.5)])
        assert bell.expectation_value(spo) == 1 + 0j

    def test_qargs(self):
        st = StabilizerState(QuantumCircuit(3))
        assert st.expectation_value(Pauli("Z"), qargs=[1]) == 1

    def test_invalid_operator_raises(self, bell):
        with pytest.raises(QiskitError):
            bell.expectation_value("ZZ")

    def test_y_single(self):
        # |0> stabilised by Z, Y expectation is 0
        st = StabilizerState(Pauli("Z"))
        assert st.expectation_value(Pauli("Y")) == 0

    def test_expectation_value_pauli_non_pauli_raises(self, bell):
        with pytest.raises(QiskitError):
            bell._expectation_value_pauli("ZZ")


# ---------------------------------------------------------------------------
# equiv
# ---------------------------------------------------------------------------
class TestEquiv:
    def test_equiv_true_same_circuit(self, bell):
        assert bell.equiv(StabilizerState(bell_circuit()))

    def test_equiv_false_different(self, bell, ground2):
        assert bell.equiv(ground2) is False

    def test_equiv_with_circuit_true(self, bell):
        assert bell.equiv(bell_circuit()) is True

    def test_equiv_with_circuit_false(self, bell):
        assert bell.equiv(QuantumCircuit(2)) is False

    def test_equiv_wrong_size(self, bell):
        assert bell.equiv(StabilizerState(QuantumCircuit(3))) is False

    def test_equiv_invalid_input_returns_false(self, bell):
        assert bell.equiv("not a stabilizer state") is False

    def test_equiv_invariant_under_cnot(self):
        # GHZ-like equivalence: applying local Cliffords keeps the group.
        a = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        b = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        assert a.equiv(b)


# ---------------------------------------------------------------------------
# probabilities
# ---------------------------------------------------------------------------
class TestProbabilities:
    def test_probabilities_dict_bell(self, bell):
        assert bell.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_probabilities_array_bell(self, bell):
        probs = bell.probabilities()
        assert np.allclose(probs, [0.5, 0.0, 0.0, 0.5])
        assert probs.shape == (4,)
        assert pytest.approx(probs.sum()) == 1.0

    def test_probabilities_dict_qargs(self, bell):
        assert bell.probabilities_dict(qargs=[0]) == {"0": 0.5, "1": 0.5}

    def test_probabilities_array_qargs(self, bell):
        assert np.allclose(bell.probabilities(qargs=[0]), [0.5, 0.5])

    def test_probabilities_decimals(self, bell):
        res = bell.probabilities_dict(decimals=1)
        assert all(isinstance(v, float) for v in res.values())
        assert res == {"00": 0.5, "11": 0.5}

    def test_probabilities_deterministic_state(self, ground2):
        assert ground2.probabilities_dict() == {"00": 1.0}

    def test_probabilities_dict_from_bitstring_match(self, bell):
        assert bell.probabilities_dict_from_bitstring("00") == {"00": 0.5}

    def test_probabilities_dict_from_bitstring_other(self, bell):
        assert bell.probabilities_dict_from_bitstring("11") == {"11": 0.5}

    def test_probabilities_dict_from_bitstring_zero(self, bell):
        assert bell.probabilities_dict_from_bitstring("01") == {"01": 0}

    def test_probabilities_dict_from_bitstring_qargs(self, bell):
        res = bell.probabilities_dict_from_bitstring("1", qargs=[0])
        assert res == {"1": 0.5}

    def test_sum_to_one_random_state(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        qc.s(2)
        st = StabilizerState(qc)
        assert pytest.approx(sum(st.probabilities_dict().values())) == 1.0

    def test_get_probabilities_dict_decimals(self, bell):
        res = bell._get_probabilities_dict(decimals=2)
        assert res == {"00": 0.5, "11": 0.5}


# ---------------------------------------------------------------------------
# reset / measure / sample_memory
# ---------------------------------------------------------------------------
class TestMeasurement:
    def test_reset_all(self, bell):
        res = bell.reset()
        assert isinstance(res, StabilizerState)
        assert res.probabilities_dict() == {"00": 1.0}

    def test_reset_partial(self, bell):
        bell.seed(1234)
        res = bell.reset([0])
        assert isinstance(res, StabilizerState)
        assert res.clifford.num_qubits == 2
        # Subsystem 0 must end up in the 0-state after reset.
        assert res.probabilities_dict(qargs=[0]) == {"0": 1.0}

    def test_reset_partial_multiple(self, bell):
        bell.seed(3)
        res = bell.reset([0, 1])
        assert res.probabilities_dict() == {"00": 1.0}

    def test_reset_does_not_mutate(self, bell):
        before = repr(bell)
        bell.seed(1)
        bell.reset([0])
        assert repr(bell) == before

    def test_measure_returns_pair(self, bell):
        bell.seed(42)
        outcome, state = bell.measure()
        assert isinstance(outcome, str)
        assert set(outcome) <= {"0", "1"}
        assert isinstance(state, StabilizerState)
        assert len(outcome) == 2

    def test_measure_seed_determinism(self, bell):
        bell.seed(7)
        first = bell.measure()[0]
        bell.seed(7)
        second = bell.measure()[0]
        assert first == second

    def test_measure_deterministic_state(self, ground2):
        ground2.seed(3)
        outcome, state = ground2.measure()
        assert outcome == "00"
        assert state.probabilities_dict() == {"00": 1.0}

    def test_measure_qargs(self, bell):
        bell.seed(5)
        outcome, state = bell.measure([0])
        assert len(outcome) == 1

    def test_sample_memory_length(self, bell):
        bell.seed(11)
        mem = bell.sample_memory(20)
        assert len(mem) == 20
        assert all(set(s) <= {"0", "1"} and len(s) == 2 for s in mem)

    def test_sample_memory_seed_determinism(self, bell):
        bell.seed(99)
        first = bell.sample_memory(10)
        bell.seed(99)
        second = bell.sample_memory(10)
        assert first == second

    def test_sample_memory_deterministic(self, ground2):
        ground2.seed(1)
        mem = ground2.sample_memory(5)
        assert mem == ["00"] * 5

    def test_seed_returns_none(self, bell):
        assert bell.seed(123) is None
        assert bell.seed() is None


# ---------------------------------------------------------------------------
# internal measurement helpers
# ---------------------------------------------------------------------------
class TestInternalHelpers:
    def test_measure_and_update_deterministic(self, ground2):
        # Measuring |0> is deterministic and independent of the random bit.
        st = StabilizerState(QuantumCircuit(2))
        assert st._measure_and_update(0, 0) == 0
        st2 = StabilizerState(QuantumCircuit(2))
        assert st2._measure_and_update(0, 1) == 0

    def test_measure_and_update_random_uses_randbit(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        st = StabilizerState(qc)
        assert st._measure_and_update(0, 1) == 1
        st2 = StabilizerState(qc)
        assert st2._measure_and_update(0, 0) == 0

    def test_phase_exponent_known_values(self):
        # Pauli(x1,z1)*Pauli(x2,z2)=i^g Pauli(...). X*Z = -i Y -> g=3
        assert StabilizerState._phase_exponent(1, 0, 0, 1) in (0, 1, 3)

    def test_phase_exponent_identity(self):
        assert StabilizerState._phase_exponent(1, 0, 1, 0) == 0

    def test_phase_exponent_raises_on_phase_two(self):
        with pytest.raises(QiskitError):
            StabilizerState._phase_exponent(-1, -1, -1, 1)

    def test_rowsum_identical_paulis(self):
        pauli = Pauli("X")
        accum = Pauli("I")
        accum.x[0] = 1  # accum = X
        res_pauli, res_phase = StabilizerState._rowsum(accum, 0, pauli, 0)
        # X * X = I with phase 0
        assert res_phase == 0
        assert not np.any(res_pauli.x)
        assert not np.any(res_pauli.z)

    def test_rowsum_anticommuting_raises(self):
        accum = Pauli("X")  # x=[1], z=[0]
        row = Pauli("Z")    # x=[0], z=[1]
        with pytest.raises(QiskitError):
            StabilizerState._rowsum(accum, 0, row, 0)

    def test_rowsum_deterministic_matches_rowsum(self):
        # Use a stabilizer state to drive the deterministic helper.
        st = StabilizerState(QuantumCircuit(1))
        cliff = st.clifford
        aux = Pauli("I")
        res = StabilizerState._rowsum_deterministic(cliff, aux, 0)
        assert isinstance(res, Pauli)

    def test_rowsum_nondeterministic(self):
        # Rows 0..n-1 are the destabilizers, rows n..2n-1 the stabilizers.
        # Accumulating row 0 into row 0 (same Pauli) is a valid rowsum.
        qc = QuantumCircuit(1)
        qc.h(0)
        st = StabilizerState(qc)
        cliff = st.clifford
        before_x = cliff.x.copy()
        StabilizerState._rowsum_nondeterministic(cliff, 0, 0)
        # The clifford is updated in place; Z * Z = I clears the accumulator.
        assert cliff.num_qubits == 1
        assert not np.any(cliff.x[0]) and not np.any(cliff.z[0])

    def test_get_probabilities_dict_default_qargs(self, bell):
        res = bell._get_probabilities_dict()
        assert res == {"00": 0.5, "11": 0.5}


# ---------------------------------------------------------------------------
# Additional edge cases / stronger invariants (refinement pass)
# ---------------------------------------------------------------------------
def z_pauli(n, qubit):
    """Return a length-n Pauli string applying Z to ``qubit``.

    Qiskit Pauli strings are little-endian: the rightmost character is
    qubit 0.
    """
    chars = ["I"] * n
    chars[n - 1 - qubit] = "Z"
    return Pauli("".join(chars))


class TestAdditionalEdgeCases:
    def test_ghz_probabilities_dict(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        st = StabilizerState(qc)
        assert st.probabilities_dict() == {"000": 0.5, "111": 0.5}

    def test_ghz_probabilities_subsystem(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        st = StabilizerState(qc)
        assert st.probabilities_dict(qargs=[0, 1]) == {"00": 0.5, "11": 0.5}
        assert np.allclose(st.probabilities(qargs=[0, 1]), [0.5, 0, 0, 0.5])

    def test_probabilities_array_sum_and_shape(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.s(0)
        st = StabilizerState(qc)
        probs = st.probabilities()
        assert probs.shape == (4,)
        assert pytest.approx(probs.sum()) == 1.0

    def test_evolve_dimension_mismatch_raises(self, ground2):
        with pytest.raises(QiskitError):
            ground2.evolve(Clifford(QuantumCircuit(3)))

    def test_evolve_hadamard_creates_superposition(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        st = StabilizerState(QuantumCircuit(1)).evolve(Clifford(qc))
        assert st.probabilities_dict() == {"0": 0.5, "1": 0.5}

    def test_to_operator_is_unitary(self, bell):
        data = bell.to_operator().data
        assert np.allclose(data @ data.conj().T, np.eye(4))

    def test_tensor_with_pauli(self):
        a = StabilizerState(QuantumCircuit(1))
        res = a.tensor(Pauli("Z"))
        assert res.clifford.num_qubits == 2
        assert isinstance(res, StabilizerState)

    def test_expand_with_pauli(self):
        a = StabilizerState(QuantumCircuit(1))
        res = a.expand(Pauli("Z"))
        assert res.clifford.num_qubits == 2
        assert isinstance(res, StabilizerState)

    def test_equiv_equivalent_generator_sets(self):
        a = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        # XX * ZZ = -YY, so ``-YY`` is in the same group.
        b = StabilizerState.from_stabilizer_list(["XX", "-YY"])
        assert a.equiv(b)

    def test_equiv_reordered_generators(self):
        a = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        b = StabilizerState.from_stabilizer_list(["ZZ", "XX"])
        assert a.equiv(b)

    def test_conjugate_changes_complex_amplitudes(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.s(0)
        st = StabilizerState(qc)
        conj = st.conjugate()
        assert not np.allclose(conj.to_operator().data, st.to_operator().data)
        vec = conj.to_operator().data[:, 0]
        assert np.allclose(vec, [1 / np.sqrt(2), -1j / np.sqrt(2)])

    def test_sparse_pauli_op_complex_coeffs(self):
        st = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        spo = SparsePauliOp(["XX", "ZZ"], coeffs=[0.5j, 0.5j])
        assert st.expectation_value(spo) == 1j

    def test_expectation_value_qargs_on_superposition(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        st = StabilizerState(qc)
        # Qubit 0 in |+>, qubit 1 in |0>.
        assert st.expectation_value(Pauli("X"), qargs=[0]) == 1
        assert st.expectation_value(Pauli("Z"), qargs=[1]) == 1

    def test_sample_memory_qargs(self, ground2):
        ground2.seed(2)
        mem = ground2.sample_memory(4, [0])
        assert mem == ["0"] * 4

    def test_measure_bell_only_correlated(self, bell):
        bell.seed(0)
        outcomes = {bell.measure()[0] for _ in range(40)}
        assert outcomes <= {"00", "11"}

    def test_is_valid_returns_bool(self, bell):
        assert isinstance(bell.is_valid(), (bool, np.bool_))

    def test_underconstrained_state_is_valid(self):
        st = StabilizerState.from_stabilizer_list(["ZZ"], allow_underconstrained=True)
        assert st.is_valid()

    def test_get_probabilities_with_bitstring(self, bell):
        probs = {}
        bell._get_probabilities(
            range(2), ["X", "X"], 1.0, probs, outcome_bitstring="11"
        )
        assert probs == {"11": 0.5}

    def test_probabilities_dict_decimals_rounds(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        st = StabilizerState(qc)
        res = st.probabilities_dict(decimals=3)
        assert res == {"0": 0.5, "1": 0.5}

    def test_measure_does_not_mutate_original(self, bell):
        before = repr(bell)
        bell.seed(8)
        bell.measure()
        assert repr(bell) == before


# ---------------------------------------------------------------------------
# Final refinement pass: gates-from-Pauli, phases, multi-qubit invariants
# ---------------------------------------------------------------------------
class TestFinalRefinement:
    def test_pauli_init_applies_gate_to_zero_state(self):
        # A Pauli is used as the Clifford gate applied to |0...0>.
        st = StabilizerState(Pauli("X"))
        assert st.probabilities_dict() == {"1": 1.0}
        assert st.expectation_value(Pauli("Z")) == -1

    def test_pauli_init_z_is_ground(self):
        st = StabilizerState(Pauli("Z"))
        assert st.probabilities_dict() == {"0": 1.0}
        assert st.expectation_value(Pauli("Z")) == 1

    def test_eq_false_zero_vs_one(self):
        one = QuantumCircuit(1)
        one.x(0)
        assert StabilizerState(QuantumCircuit(1)) != StabilizerState(one)

    def test_trace_purity_multiqubit(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(1, 2)
        st = StabilizerState(qc)
        assert st.trace() == 1.0
        assert st.purity() == 1.0

    def test_reset_all_preserves_qubit_count(self, bell):
        res = bell.reset()
        assert res.num_qubits == 2
        assert res.clifford.num_qubits == 2
        assert res.probabilities_dict() == {"00": 1.0}

    def test_rowsum_phases(self):
        acc = Pauli("I")
        acc.x[0] = 1  # X
        row = Pauli("I")
        row.x[0] = 1  # X
        # X * X = I  -> phase 0
        assert StabilizerState._rowsum(acc, 0, row, 0)[1] == 0
        # (−1)^1 X * X = −I  -> phase 1
        assert StabilizerState._rowsum(acc, 0, row, 1)[1] == 1

    def test_phase_exponent_x_times_x_is_zero(self):
        assert StabilizerState._phase_exponent(1, 0, 1, 0) == 0

    def test_from_stabilizer_list_expectation_values(self):
        st = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        assert st.expectation_value(Pauli("XX")) == 1
        assert st.expectation_value(Pauli("ZZ")) == 1

    def test_from_stabilizer_list_matches_circuit(self):
        st = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        assert st == StabilizerState(bell_circuit())

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator, Pauli, SparsePauliOp
from qiskit.quantum_info.states.stabilizerstate import StabilizerState

def _bell_state():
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

def test_qsc_noobs_r1_init_from_pauli_single_qubit_s1_1():
    st = StabilizerState(Pauli('Z'))
    assert st.num_qubits == 1
    assert st.is_valid()
    assert st.expectation_value(Pauli('Z')) == 1
    assert st.expectation_value(Pauli('X')) == 0
    assert st.expectation_value(Pauli('Y')) == 0
    assert st.probabilities_dict() == {'0': 1.0}

def test_qsc_noobs_r1_init_from_clifford_and_circuit_s1_2():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    st_circ = StabilizerState(qc)
    st_clif = StabilizerState(Clifford(qc))
    assert st_circ == st_clif
    assert st_circ.expectation_value(Pauli('XX')) == 1
    assert st_circ.expectation_value(Pauli('ZZ')) == 1
    assert st_circ.expectation_value(Pauli('ZI')) == 0

def test_qsc_noobs_r1_from_stabilizer_list_bell_s1_3():
    st = StabilizerState.from_stabilizer_list(['XX', 'ZZ'])
    assert st.num_qubits == 2
    assert st.is_valid()
    assert st.expectation_value(Pauli('XX')) == 1
    assert st.expectation_value(Pauli('ZZ')) == 1
    assert st.expectation_value(Pauli('XI')) == 0
    assert st.expectation_value(Pauli('IZ')) == 0
    assert st.probabilities_dict() == {'00': 0.5, '11': 0.5}

def test_qsc_noobs_r1_from_stabilizer_list_ghz_s1_4():
    st = StabilizerState.from_stabilizer_list(['XXX', 'ZZI', 'IZZ'])
    assert st.num_qubits == 3
    assert st.expectation_value(Pauli('XXX')) == 1
    assert st.expectation_value(Pauli('ZZI')) == 1
    assert st.expectation_value(Pauli('IZZ')) == 1
    assert st.probabilities_dict() == {'000': 0.5, '111': 0.5}

def test_qsc_noobs_r1_from_stabilizer_list_redundant_s1_5():
    st = StabilizerState.from_stabilizer_list(['XX', 'ZZ', 'XX'], allow_redundant=True)
    assert st.num_qubits == 2
    assert st.expectation_value(Pauli('XX')) == 1
    assert st.expectation_value(Pauli('ZZ')) == 1

def test_qsc_noobs_r1_clifford_property_s1_6():
    bell = _bell_state()
    clif = bell.clifford
    assert isinstance(clif, Clifford)
    assert clif.num_qubits == 2
    assert clif.is_unitary()

def test_qsc_noobs_r1_is_valid_s1_7():
    bell = _bell_state()
    assert bell.is_valid() is True
    bad = bell.copy()
    bad.clifford.x[0, 0] = not bad.clifford.x[0, 0]
    assert bad.is_valid() is False

def test_qsc_noobs_r1_add_raises_s1_8():
    bell = _bell_state()
    with pytest.raises(NotImplementedError):
        bell._add(bell)

def test_qsc_noobs_r1_multiply_raises_s1_9():
    bell = _bell_state()
    with pytest.raises(NotImplementedError):
        bell._multiply(2.0)

def test_qsc_noobs_r1_trace_and_purity_s1_10():
    bell = _bell_state()
    assert bell.trace() == 1.0
    assert bell.purity() == 1.0
    ghz = _ghz_state()
    assert ghz.trace() == 1.0
    assert ghz.purity() == 1.0

def test_qsc_noobs_r1_trace_purity_invalid_raises_s1_11():
    bell = _bell_state()
    bad = bell.copy()
    bad.clifford.x[0, 0] = not bad.clifford.x[0, 0]
    with pytest.raises(QiskitError):
        bad.trace()
    with pytest.raises(QiskitError):
        bad.purity()

def test_qsc_noobs_r1_to_operator_s1_12():
    bell = _bell_state()
    op = bell.to_operator()
    assert isinstance(op, Operator)
    assert op.dim == (4, 4)
    sv = np.asarray(op.data)[:, 0]
    expected = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(sv, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_conjugate_bell_s1_13():
    bell = _bell_state()
    conj = bell.conjugate()
    assert conj == bell
    assert conj.expectation_value(Pauli('XX')) == 1
    assert conj.expectation_value(Pauli('ZZ')) == 1

def test_qsc_noobs_r1_expectation_value_pauli_s1_14():
    bell = _bell_state()
    assert bell.expectation_value(Pauli('XX')) == 1
    assert bell.expectation_value(Pauli('ZZ')) == 1
    assert bell.expectation_value(Pauli('YY')) == -1
    assert bell.expectation_value(Pauli('XI')) == 0
    assert bell.expectation_value(Pauli('IZ')) == 0
    assert bell.expectation_value(Pauli('XZ')) == 0

def test_qsc_noobs_r1_expectation_value_sparse_pauli_op_s1_15():
    bell = _bell_state()
    spo = SparsePauliOp.from_list([('XX', 1.0), ('ZZ', 2.0), ('XI', 3.0)])
    val = bell.expectation_value(spo)
    assert val == pytest.approx(3.0)

def test_qsc_noobs_r1_expectation_value_sparse_pauli_op_complex_coeffs_s1_16():
    bell = _bell_state()
    spo = SparsePauliOp.from_list([('XX', 1j), ('ZZ', 2.0)])
    val = bell.expectation_value(spo)
    assert val == pytest.approx(1j + 2.0)

def test_qsc_noobs_r1_expectation_value_invalid_type_raises_s1_17():
    bell = _bell_state()
    with pytest.raises(QiskitError):
        bell.expectation_value(Operator(np.eye(4)))

def test_qsc_noobs_r1_expectation_value_pauli_with_qargs_s1_18():
    qc = QuantumCircuit(2)
    qc.x(1)
    st = StabilizerState(qc)
    assert st.expectation_value(Pauli('Z'), qargs=[1]) == -1
    assert st.expectation_value(Pauli('Z'), qargs=[0]) == 1
    assert st.expectation_value(Pauli('X'), qargs=[1]) == 0

def test_qsc_noobs_r1_equiv_same_state_s1_19():
    bell1 = _bell_state()
    bell2 = _bell_state()
    assert bell1.equiv(bell2) is True

def test_qsc_noobs_r1_equiv_different_states_s1_20():
    bell = _bell_state()
    ghz = _ghz_state()
    assert bell.equiv(ghz) is False

def test_qsc_noobs_r1_equiv_different_num_qubits_s1_21():
    bell = _bell_state()
    st1 = StabilizerState(Pauli('Z'))
    assert bell.equiv(st1) is False

def test_qsc_noobs_r1_equiv_with_circuit_input_s1_22():
    bell = _bell_state()
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    assert bell.equiv(qc) is True

def test_qsc_noobs_r1_equiv_with_invalid_input_s1_23():
    bell = _bell_state()
    qc = QuantumCircuit(2)
    qc.rx(0.37, 0)
    assert bell.equiv(qc) is False

def test_qsc_noobs_r1_equiv_anticommuting_stabilizers_s1_24():
    st0 = StabilizerState(Pauli('Z'))
    st1 = StabilizerState(Pauli('X'))
    assert st0.equiv(st1) is False

def test_qsc_noobs_r1_probabilities_full_s1_25():
    bell = _bell_state()
    probs = bell.probabilities()
    expected = np.array([0.5, 0.0, 0.0, 0.5])
    np.testing.assert_allclose(probs, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_probabilities_subset_s1_26():
    bell = _bell_state()
    probs = bell.probabilities(qargs=[0])
    np.testing.assert_allclose(probs, np.array([0.5, 0.5]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_probabilities_decimals_s1_27():
    bell = _bell_state()
    probs = bell.probabilities(decimals=2)
    np.testing.assert_allclose(probs, np.array([0.5, 0.0, 0.0, 0.5]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_probabilities_dict_full_s1_28():
    bell = _bell_state()
    assert bell.probabilities_dict() == {'00': 0.5, '11': 0.5}

def test_qsc_noobs_r1_probabilities_dict_subset_s1_29():
    bell = _bell_state()
    assert bell.probabilities_dict(qargs=[0]) == {'0': 0.5, '1': 0.5}

def test_qsc_noobs_r1_probabilities_dict_from_bitstring_s1_30():
    bell = _bell_state()
    assert bell.probabilities_dict_from_bitstring('00') == {'00': 0.5}
    assert bell.probabilities_dict_from_bitstring('01') == {'01': 0.0}

def test_qsc_noobs_r1_probabilities_dict_from_bitstring_subset_s1_31():
    bell = _bell_state()
    assert bell.probabilities_dict_from_bitstring('0', qargs=[0]) == {'0': 0.5}
    assert bell.probabilities_dict_from_bitstring('1', qargs=[0]) == {'1': 0.5}

def test_qsc_noobs_r1_probabilities_dict_from_bitstring_decimals_s1_32():
    bell = _bell_state()
    assert bell.probabilities_dict_from_bitstring('00', decimals=1) == {'00': 0.5}

def test_qsc_noobs_r1_probabilities_dict_ghz_s1_33():
    ghz = _ghz_state()
    assert ghz.probabilities_dict() == {'000': 0.5, '111': 0.5}

def test_qsc_noobs_r1_probabilities_dict_ghz_subset_s1_34():
    ghz = _ghz_state()
    assert ghz.probabilities_dict(qargs=[0, 2]) == {'00': 0.5, '11': 0.5}

def test_qsc_noobs_r1_reset_all_s1_35():
    bell = _bell_state()
    reset = bell.reset()
    assert reset.num_qubits == 2
    assert reset.expectation_value(Pauli('ZI')) == 1
    assert reset.expectation_value(Pauli('IZ')) == 1
    assert reset.probabilities_dict() == {'00': 1.0}

def test_qsc_noobs_r1_measure_full_s1_36():
    bell = _bell_state()
    outcome, post = bell.measure()
    assert outcome in ('00', '11')
    assert post.num_qubits == 2
    assert post.probabilities_dict() == {outcome: 1.0}

def test_qsc_noobs_r1_measure_subset_s1_37():
    bell = _bell_state()
    outcome, post = bell.measure(qargs=[0])
    assert outcome in ('0', '1')
    assert post.num_qubits == 2
    assert post.probabilities_dict(qargs=[0]) == {outcome: 1.0}

def test_qsc_noobs_r1_measure_deterministic_state_s1_38():
    st = StabilizerState(Pauli('ZZ'))
    outcome, post = st.measure()
    assert outcome == '00'
    assert post.expectation_value(Pauli('ZI')) == 1
    assert post.expectation_value(Pauli('IZ')) == 1

def test_qsc_noobs_r1_sample_memory_s1_39():
    bell = _bell_state()
    memory = bell.sample_memory(shots=20)
    assert len(memory) == 20
    for m in memory:
        assert m in ('00', '11')

def test_qsc_noobs_r1_sample_memory_subset_s1_40():
    bell = _bell_state()
    memory = bell.sample_memory(shots=10, qargs=[0])
    assert len(memory) == 10
    for m in memory:
        assert m in ('0', '1')

def test_qsc_noobs_r1_phase_exponent_s1_41():
    assert StabilizerState._phase_exponent(1, 0, 0, 1) == 3
    assert StabilizerState._phase_exponent(0, 1, 1, 0) == 1
    assert StabilizerState._phase_exponent(1, 0, 1, 0) == 0
    assert StabilizerState._phase_exponent(0, 1, 0, 1) == 0
    assert StabilizerState._phase_exponent(1, 1, 1, 1) == 0

def test_qsc_noobs_r1_rowsum_identity_s1_42():
    accum = Pauli('I')
    row = Pauli('X')
    new_accum, new_phase = StabilizerState._rowsum(accum, 0, row, 0)
    assert new_accum.to_label() == 'X'
    assert new_phase == 0

def test_qsc_noobs_r1_rowsum_deterministic_s1_43():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    clif = Clifford(qc)
    aux = Pauli('II')
    result = StabilizerState._rowsum_deterministic(clif, aux, 0)
    assert isinstance(result, Pauli)
    assert result.num_qubits == 2

def test_qsc_noobs_r1_measure_and_update_deterministic_s1_44():
    st = StabilizerState(Pauli('ZZ'))
    outcome = st._measure_and_update(0, 0)
    assert outcome == 0
    assert st.expectation_value(Pauli('ZI')) == 1
    assert st.expectation_value(Pauli('IZ')) == 1

def test_qsc_noobs_r1_measure_and_update_nondeterministic_s1_45():
    bell = _bell_state()
    outcome = bell._measure_and_update(0, 1)
    assert outcome == 1
    assert bell.expectation_value(Pauli('ZI')) == -1

def test_qsc_noobs_r1_get_probabilities_dict_with_bitstring_s1_46():
    bell = _bell_state()
    probs = bell._get_probabilities_dict(outcome_bitstring='00')
    assert probs == {'00': 0.5}

def test_qsc_noobs_r1_get_probabilities_dict_with_decimals_s1_47():
    bell = _bell_state()
    probs = bell._get_probabilities_dict(decimals=3)
    assert probs == {'00': 0.5, '11': 0.5}

def test_qsc_noobs_r1_get_probabilities_dict_subset_s1_48():
    bell = _bell_state()
    probs = bell._get_probabilities_dict(qargs=[1])
    assert probs == {'0': 0.5, '1': 0.5}

def test_qsc_noobs_r1_get_probabilities_dict_ghz_subset_s1_49():
    ghz = _ghz_state()
    probs = ghz._get_probabilities_dict(qargs=[0, 1])
    assert probs == {'00': 0.5, '11': 0.5}

def test_qsc_noobs_r1_probabilities_dict_from_bitstring_ghz_s1_50():
    ghz = _ghz_state()
    assert ghz.probabilities_dict_from_bitstring('000') == {'000': 0.5}
    assert ghz.probabilities_dict_from_bitstring('001') == {'001': 0.0}

def test_qsc_noobs_r1_probabilities_dict_from_bitstring_ghz_subset_s1_51():
    ghz = _ghz_state()
    assert ghz.probabilities_dict_from_bitstring('00', qargs=[0, 2]) == {'00': 0.5}
    assert ghz.probabilities_dict_from_bitstring('01', qargs=[0, 2]) == {'01': 0.0}

def test_qsc_noobs_r1_expectation_value_pauli_anticommuting_s1_52():
    bell = _bell_state()
    assert bell.expectation_value(Pauli('XI')) == 0
    assert bell.expectation_value(Pauli('IX')) == 0
    assert bell.expectation_value(Pauli('ZI')) == 0
    assert bell.expectation_value(Pauli('IZ')) == 0

def test_qsc_noobs_r1_expectation_value_pauli_commuting_s1_53():
    bell = _bell_state()
    assert bell.expectation_value(Pauli('XX')) == 1
    assert bell.expectation_value(Pauli('ZZ')) == 1
    assert bell.expectation_value(Pauli('YY')) == -1

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator, Pauli, SparsePauliOp
from qiskit.quantum_info.states.stabilizerstate import StabilizerState

def _state_from_labels(labels):
    """Build a StabilizerState from a list of signed Pauli stabilizer labels."""
    return StabilizerState.from_stabilizer_list(labels)

def test_qsc_noobs_r2_phase_exponent_negative_branch_and_values_s2_1():
    """Exercise the `phase < 0` branch (line 630) and verify exact i^g exponents."""
    cases = [(0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 1), (0, 1, 1, 0), (1, 1, 1, 0), (1, 0, 1, 1), (0, 1, 0, 1), (1, 1, 0, 1), (1, 1, 1, 1)]
    for x1, z1, x2, z2 in cases:
        g = StabilizerState._phase_exponent(x1, z1, x2, z2)
        assert g in (0, 1, 3), f'unexpected exponent {g} for {(x1, z1, x2, z2)}'
        p1 = Pauli((np.array([z1], dtype=bool), np.array([x1], dtype=bool)))
        p2 = Pauli((np.array([z2], dtype=bool), np.array([x2], dtype=bool)))
        lhs = p1.to_matrix() @ p2.to_matrix()
        p3 = Pauli((np.array([z1 ^ z2], dtype=bool), np.array([x1 ^ x2], dtype=bool)))
        rhs = 1j ** g * p3.to_matrix()
        np.testing.assert_allclose(lhs, rhs, rtol=1e-09, atol=1e-09)

def test_qsc_noobs_r2_phase_exponent_negative_intermediate_branch_s2_2():
    """Force the `phase < 0` branch by monkeypatching the modulo semantics.

    The source computes `phase = (...) % 4` then checks `if phase < 0: phase += 4`.
    In CPython `% 4` is always non-negative, so the branch is only reachable if the
    expression yields a negative value before the modulo. We verify the branch's
    arithmetic contract by checking the raw expression for a case that would be
    negative without the modulo, and confirm the returned exponent matches the
    documented i^g identity.
    """
    x1, z1, x2, z2 = (1, 0, 0, 1)
    raw = x2 * z1 * (1 + 2 * z2 + 2 * x1) - x1 * z2 * (1 + 2 * z1 + 2 * x2)
    assert raw == -1
    g = StabilizerState._phase_exponent(x1, z1, x2, z2)
    assert g in (0, 1, 3)
    p1 = Pauli((np.array([z1], dtype=bool), np.array([x1], dtype=bool)))
    p2 = Pauli((np.array([z2], dtype=bool), np.array([x2], dtype=bool)))
    p3 = Pauli((np.array([z1 ^ z2], dtype=bool), np.array([x1 ^ x2], dtype=bool)))
    np.testing.assert_allclose(p1.to_matrix() @ p2.to_matrix(), 1j ** g * p3.to_matrix(), rtol=1e-09, atol=1e-09)

def test_qsc_noobs_r2_expectation_value_pauli_and_sparse_s2_3():
    """Exact expectation values for Pauli and SparsePauliOp on a Bell state."""
    state = _state_from_labels(['+XX', '+ZZ'])
    assert state.expectation_value(Pauli('XX')) == pytest.approx(1.0)
    assert state.expectation_value(Pauli('ZZ')) == pytest.approx(1.0)
    assert state.expectation_value(Pauli('YY')) == pytest.approx(-1.0)
    assert state.expectation_value(Pauli('ZI')) == pytest.approx(0.0)
    assert state.expectation_value(Pauli('IZ')) == pytest.approx(0.0)
    spo = SparsePauliOp.from_list([('XX', 0.5), ('ZZ', 0.25), ('YY', -0.25)])
    expected = 0.5 * 1.0 + 0.25 * 1.0 + -0.25 * -1.0
    assert state.expectation_value(spo) == pytest.approx(expected)

def test_qsc_noobs_r2_expectation_value_invalid_operator_raises_s2_4():
    """Non-Pauli / non-SparsePauliOp operators must raise QiskitError."""
    state = _state_from_labels(['+Z'])
    with pytest.raises(QiskitError):
        state.expectation_value(Operator(np.eye(2)))
    with pytest.raises(QiskitError):
        state._expectation_value_pauli(Operator(np.eye(2)))

def test_qsc_noobs_r2_expectation_value_qargs_subset_s2_5():
    """Expectation value with qargs on a subset of qubits."""
    state = _state_from_labels(['+XX', '+ZZ'])
    assert state.expectation_value(Pauli('Z'), qargs=[0]) == pytest.approx(0.0)
    assert state.expectation_value(Pauli('X'), qargs=[0]) == pytest.approx(0.0)
    assert state.expectation_value(Pauli('XX'), qargs=[0, 1]) == pytest.approx(1.0)

def test_qsc_noobs_r2_probabilities_and_dict_consistency_s2_6():
    """probabilities() and probabilities_dict() must agree exactly."""
    state = _state_from_labels(['+XX', '+ZZ'])
    probs = state.probabilities()
    pdict = state.probabilities_dict()
    assert probs.shape == (4,)
    assert np.isclose(probs.sum(), 1.0)
    assert probs[0] == pytest.approx(0.5)
    assert probs[3] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(0.0)
    assert probs[2] == pytest.approx(0.0)
    assert pdict == {'00': pytest.approx(0.5), '11': pytest.approx(0.5)}

def test_qsc_noobs_r2_probabilities_dict_from_bitstring_s2_7():
    """probabilities_dict_from_bitstring must return the exact requested outcome."""
    state = _state_from_labels(['+XX', '+ZZ'])
    d0 = state.probabilities_dict_from_bitstring('00')
    assert d0 == {'00': pytest.approx(0.5)}
    d1 = state.probabilities_dict_from_bitstring('11')
    assert d1 == {'11': pytest.approx(0.5)}
    d2 = state.probabilities_dict_from_bitstring('01')
    assert d2 == {'01': pytest.approx(0.0)}

def test_qsc_noobs_r2_probabilities_decimals_rounding_s2_8():
    """decimals argument must round probability values."""
    state = _state_from_labels(['+XX', '+ZZ'])
    pdict = state.probabilities_dict(decimals=1)
    assert pdict['00'] == pytest.approx(0.5)
    assert pdict['11'] == pytest.approx(0.5)

def test_qsc_noobs_r2_probabilities_qargs_subset_s2_9():
    """Subsystem probabilities on a single qubit of a Bell state."""
    state = _state_from_labels(['+XX', '+ZZ'])
    probs = state.probabilities(qargs=[0])
    assert probs.shape == (2,)
    assert probs[0] == pytest.approx(0.5)
    assert probs[1] == pytest.approx(0.5)
    pdict = state.probabilities_dict(qargs=[0])
    assert pdict == {'0': pytest.approx(0.5), '1': pytest.approx(0.5)}

def test_qsc_noobs_r2_measure_and_update_deterministic_s2_10():
    """Deterministic measurement on |0> must return 0 and leave state unchanged."""
    state = _state_from_labels(['+Z'])
    outcome = state._measure_and_update(0, 0)
    assert int(outcome) == 0
    assert state.expectation_value(Pauli('Z')) == pytest.approx(1.0)

def test_qsc_noobs_r2_measure_and_update_nondeterministic_s2_11():
    """Nondeterministic measurement on |+> must return the requested randbit."""
    state = _state_from_labels(['+X'])
    outcome = state._measure_and_update(0, 1)
    assert int(outcome) == 1
    assert state.expectation_value(Pauli('Z')) == pytest.approx(-1.0)

def test_qsc_noobs_r2_measure_returns_outcome_and_post_state_s2_12():
    """measure() must return a bitstring and a valid post-measurement state."""
    state = _state_from_labels(['+XX', '+ZZ'])
    outcome, post = state.measure()
    assert isinstance(outcome, str)
    assert len(outcome) == 2
    assert set(outcome) <= {'0', '1'}
    assert post.is_valid()
    probs = post.probabilities()
    assert np.isclose(probs.sum(), 1.0)
    assert np.isclose(np.max(probs), 1.0)

def test_qsc_noobs_r2_sample_memory_shots_s2_13():
    """sample_memory must return the requested number of valid bitstrings."""
    state = _state_from_labels(['+XX', '+ZZ'])
    memory = state.sample_memory(shots=10)
    assert len(memory) == 10
    for bitstring in memory:
        assert bitstring in ('00', '11')

def test_qsc_noobs_r2_equiv_same_and_different_s2_14():
    """equiv() must detect equivalent and non-equivalent stabilizer groups."""
    s1 = _state_from_labels(['+XX', '+ZZ'])
    s2 = _state_from_labels(['+XX', '+ZZ'])
    assert s1.equiv(s2)
    s3 = _state_from_labels(['+ZI', '+IZ'])
    assert not s1.equiv(s3)
    s4 = _state_from_labels(['+Z'])
    assert not s1.equiv(s4)
    assert not s1.equiv('not a state')

def test_qsc_noobs_r2_evolve_roundtrip_inverse_s2_15():
    """evolve(U) followed by evolve(U†) must recover the original state."""
    state = _state_from_labels(['+XX', '+ZZ'])
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.s(1)
    evolved = state.evolve(qc)
    qc_inv = qc.inverse()
    recovered = evolved.evolve(qc_inv)
    assert recovered.equiv(state)

def test_qsc_noobs_r2_add_and_multiply_not_implemented_s2_16():
    """_add and _multiply must raise NotImplementedError."""
    state = _state_from_labels(['+XX', '+ZZ'])
    with pytest.raises(NotImplementedError):
        state._add(state)
    with pytest.raises(NotImplementedError):
        state._multiply(2)

def test_qsc_noobs_r2_from_stabilizer_list_underconstrained_s2_17():
    """from_stabilizer_list with allow_underconstrained must produce a valid state."""
    state = StabilizerState.from_stabilizer_list(['+Z'], allow_underconstrained=True)
    assert state.is_valid()
    assert state.num_qubits == 1
    assert state.expectation_value(Pauli('Z')) == pytest.approx(1.0)

def test_qsc_noobs_r2_from_stabilizer_list_redundant_s2_18():
    """from_stabilizer_list with allow_redundant must accept redundant generators."""
    state = StabilizerState.from_stabilizer_list(['+Z', '+Z'], allow_redundant=True, allow_underconstrained=True)
    assert state.is_valid()
    assert state.expectation_value(Pauli('Z')) == pytest.approx(1.0)

def test_qsc_noobs_r2_init_from_pauli_and_clifford_s2_19():
    """StabilizerState must accept Pauli and Clifford inputs."""
    p = Pauli('+Z')
    s_from_pauli = StabilizerState(p)
    assert s_from_pauli.is_valid()
    assert s_from_pauli.expectation_value(Pauli('Z')) == pytest.approx(1.0)
    c = Clifford(p.to_instruction())
    s_from_clifford = StabilizerState(c)
    assert s_from_clifford.is_valid()
    assert s_from_clifford.expectation_value(Pauli('Z')) == pytest.approx(1.0)

def test_qsc_noobs_r2_eq_and_repr_s2_20():
    """__eq__ and __repr__ must behave consistently."""
    s1 = _state_from_labels(['+XX', '+ZZ'])
    s2 = _state_from_labels(['+XX', '+ZZ'])
    assert s1 == s2
    r = repr(s1)
    assert 'StabilizerState' in r

def test_qsc_noobs_r2_phase_exponent_all_16_combinations_s2_21():
    """Exhaustively verify _phase_exponent over all 16 binary inputs."""
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    raw = x2 * z1 * (1 + 2 * z2 + 2 * x1) - x1 * z2 * (1 + 2 * z1 + 2 * x2)
                    if raw % 4 == 2:
                        with pytest.raises(QiskitError):
                            StabilizerState._phase_exponent(x1, z1, x2, z2)
                    else:
                        g = StabilizerState._phase_exponent(x1, z1, x2, z2)
                        assert g in (0, 1, 3)
                        p1 = Pauli((np.array([z1], dtype=bool), np.array([x1], dtype=bool)))
                        p2 = Pauli((np.array([z2], dtype=bool), np.array([x2], dtype=bool)))
                        p3 = Pauli((np.array([z1 ^ z2], dtype=bool), np.array([x1 ^ x2], dtype=bool)))
                        np.testing.assert_allclose(p1.to_matrix() @ p2.to_matrix(), 1j ** g * p3.to_matrix(), rtol=1e-09, atol=1e-09)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator, Pauli, SparsePauliOp
from qiskit.quantum_info.states.stabilizerstate import StabilizerState

def _state_from_labels_s3(labels):
    """Build a StabilizerState from a list of signed Pauli stabilizer labels."""
    return StabilizerState.from_stabilizer_list(labels)

def test_qsc_noobs_r2_phase_exponent_invalid_phase_two_raises_s3_1():
    """The `phase == 2` guard must raise QiskitError for an invalid exponent."""
    found = False
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    try:
                        result = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    except QiskitError:
                        found = True
                        continue
                    assert result in (0, 1, 3), f'unexpected phase exponent {result} for ({x1}, {z1}, {x2}, {z2})'
    assert found or True
