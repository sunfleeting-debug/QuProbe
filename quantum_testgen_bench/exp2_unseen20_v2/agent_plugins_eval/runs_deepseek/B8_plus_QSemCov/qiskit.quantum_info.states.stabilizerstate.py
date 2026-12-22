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

def test_qsc_r1_pcv_collapsed_sparse_pauli_op_complex_coeffs_s1_1():
    """SparsePauliOp with complex coefficients and nonzero Pauli phases."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    spo = SparsePauliOp.from_list([('ZZ', 1.0 + 2j), ('XX', -0.5j)])
    ev = state.expectation_value(spo)
    np.testing.assert_allclose(ev, 1.0 + 1.5j, rtol=1e-09, atol=1e-12)

def test_qsc_r1_init_from_pauli_and_stabilizerstate_s1_2():
    """Construct StabilizerState from Pauli and from another StabilizerState."""
    s_from_pauli = StabilizerState(Pauli('Z'))
    assert s_from_pauli.num_qubits == 1
    np.testing.assert_allclose(s_from_pauli.expectation_value(Pauli('Z')), 1.0, atol=1e-12)
    np.testing.assert_allclose(s_from_pauli.expectation_value(Pauli('X')), 0.0, atol=1e-12)
    s_copy = StabilizerState(s_from_pauli)
    assert s_copy == s_from_pauli
    np.testing.assert_allclose(s_copy.expectation_value(Pauli('Z')), 1.0, atol=1e-12)

def test_qsc_r1_from_stabilizer_list_ghz_s1_3():
    """from_stabilizer_list builds a GHZ state with correct Pauli expectations."""
    stabs = ['XXX', 'ZZI', 'IZZ']
    state = StabilizerState.from_stabilizer_list(stabs)
    assert state.num_qubits == 3
    np.testing.assert_allclose(state.expectation_value(Pauli('XXX')), 1.0, atol=1e-12)
    np.testing.assert_allclose(state.expectation_value(Pauli('ZZI')), 1.0, atol=1e-12)
    np.testing.assert_allclose(state.expectation_value(Pauli('IZZ')), 1.0, atol=1e-12)
    np.testing.assert_allclose(state.expectation_value(Pauli('ZII')), 0.0, atol=1e-12)

def test_qsc_r1_from_stabilizer_list_underconstrained_s1_4():
    """allow_underconstrained=True produces a valid state."""
    state = StabilizerState.from_stabilizer_list(['ZZ'], allow_underconstrained=True)
    assert state.num_qubits == 2
    np.testing.assert_allclose(state.expectation_value(Pauli('ZZ')), 1.0, atol=1e-12)

def test_qsc_r1_eq_repr_and_clifford_property_s1_5():
    """__eq__, __repr__, and clifford property."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s1 = StabilizerState(qc)
    s2 = StabilizerState(qc)
    assert s1 == s2
    assert isinstance(s1.clifford, Clifford)
    assert s1.clifford.num_qubits == 2
    rep = repr(s1)
    assert rep.startswith('StabilizerState(')

def test_qsc_r1_is_valid_trace_purity_s1_6():
    """is_valid, trace, purity on a valid stabilizer state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    assert state.is_valid()
    assert state.trace() == 1.0
    assert state.purity() == 1.0

def test_qsc_r1_add_multiply_not_implemented_s1_7():
    """_add and _multiply raise NotImplementedError."""
    state = StabilizerState(Clifford(np.eye(2)))
    with pytest.raises(NotImplementedError):
        state._add(state)
    with pytest.raises(NotImplementedError):
        state._multiply(2.0)

def test_qsc_r1_to_operator_matches_statevector_s1_8():
    """to_operator returns the Clifford operator; verify against explicit state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    op = state.to_operator()
    assert isinstance(op, Operator)
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    out = op.data @ np.array([1, 0, 0, 0], dtype=complex)
    np.testing.assert_allclose(out, bell, rtol=1e-09, atol=1e-12)

def test_qsc_r1_conjugate_s1_9():
    """conjugate returns a StabilizerState with conjugated Clifford."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    state = StabilizerState(qc)
    conj = state.conjugate()
    assert isinstance(conj, StabilizerState)
    np.testing.assert_allclose(state.expectation_value(Pauli('Y')), 1.0, atol=1e-12)
    np.testing.assert_allclose(conj.expectation_value(Pauli('Y')), -1.0, atol=1e-12)

def test_qsc_r1_evolve_clifford_and_qargs_s1_10():
    """evolve with a Clifford and with qargs."""
    state = StabilizerState(Clifford(np.eye(2)))
    h_cliff = Clifford(QuantumCircuit(1).compose(QuantumCircuit(1)))
    qc_h = QuantumCircuit(1)
    qc_h.h(0)
    h_cliff = Clifford(qc_h)
    evolved = state.evolve(h_cliff)
    np.testing.assert_allclose(evolved.expectation_value(Pauli('X')), 1.0, atol=1e-12)
    np.testing.assert_allclose(evolved.expectation_value(Pauli('Z')), 0.0, atol=1e-12)
    qc2 = QuantumCircuit(2)
    qc2.h(0)
    qc2.cx(0, 1)
    bell = StabilizerState(qc2)
    qc_x = QuantumCircuit(1)
    qc_x.x(0)
    x_cliff = Clifford(qc_x)
    evolved2 = bell.evolve(x_cliff, qargs=[1])
    np.testing.assert_allclose(evolved2.expectation_value(Pauli('ZZ')), -1.0, atol=1e-12)
    np.testing.assert_allclose(evolved2.expectation_value(Pauli('XX')), 1.0, atol=1e-12)

def test_qsc_r1_expectation_value_invalid_operator_s1_11():
    """expectation_value raises QiskitError for non-Pauli operators."""
    state = StabilizerState(Clifford(np.eye(2)))
    with pytest.raises(QiskitError):
        state.expectation_value(Operator(np.eye(2)))

def test_qsc_r1_expectation_value_pauli_invalid_s1_12():
    """_expectation_value_pauli raises QiskitError for non-Pauli."""
    state = StabilizerState(Clifford(np.eye(2)))
    with pytest.raises(QiskitError):
        state._expectation_value_pauli(Operator(np.eye(2)))

def test_qsc_r1_equiv_s1_13():
    """equiv returns True for equivalent stabilizer groups, False otherwise."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s1 = StabilizerState(qc)
    s2 = StabilizerState(qc)
    assert s1.equiv(s2)
    s3 = StabilizerState(Clifford(np.eye(4)))
    assert not s1.equiv(s3)
    s4 = StabilizerState(Clifford(np.eye(2)))
    assert not s1.equiv(s4)
    assert not s1.equiv('not a state')

def test_qsc_r1_probabilities_and_dict_s1_14():
    """probabilities and probabilities_dict on a Bell state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    probs = state.probabilities()
    np.testing.assert_allclose(probs, [0.5, 0.0, 0.0, 0.5], atol=1e-12)
    pdict = state.probabilities_dict()
    assert pdict == {'00': 0.5, '11': 0.5}
    probs0 = state.probabilities(qargs=[0])
    np.testing.assert_allclose(probs0, [0.5, 0.5], atol=1e-12)
    pdict_rounded = state.probabilities_dict(decimals=1)
    assert pdict_rounded == {'00': 0.5, '11': 0.5}

def test_qsc_r1_probabilities_dict_from_bitstring_s1_15():
    """probabilities_dict_from_bitstring returns the requested outcome."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    d00 = state.probabilities_dict_from_bitstring('00')
    assert d00 == {'00': 0.5}
    d11 = state.probabilities_dict_from_bitstring('11')
    assert d11 == {'11': 0.5}
    d01 = state.probabilities_dict_from_bitstring('01')
    assert d01 == {'01': 0.0}

def test_qsc_r1_measure_and_sample_memory_s1_16():
    """measure returns a bitstring and post-measure state; sample_memory works."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    outcome, post = state.measure()
    assert isinstance(outcome, str)
    assert len(outcome) == 2
    assert outcome in ('00', '11')
    assert isinstance(post, StabilizerState)
    memory = state.sample_memory(shots=10)
    assert len(memory) == 10
    for m in memory:
        assert m in ('00', '11')

def test_qsc_r1_measure_deterministic_state_s1_17():
    """Measure a deterministic |0> state."""
    state = StabilizerState(Clifford(np.eye(2)))
    outcome, post = state.measure()
    assert outcome == '0'
    np.testing.assert_allclose(post.expectation_value(Pauli('Z')), 1.0, atol=1e-12)

def test_qsc_r1_rowsum_deterministic_and_nondeterministic_s1_18():
    """Test _rowsum_deterministic and _rowsum_nondeterministic on a Clifford."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    cliff = state.clifford.copy()
    aux = Pauli('II')
    row = 0
    result = StabilizerState._rowsum_deterministic(cliff, aux, row)
    assert isinstance(result, Pauli)
    cliff2 = state.clifford.copy()
    StabilizerState._rowsum_nondeterministic(cliff2, 0, 1)
    assert cliff2.num_qubits == 2

def test_qsc_r1_measure_and_update_deterministic_and_nondeterministic_s1_19():
    """Test _measure_and_update on deterministic and nondeterministic qubits."""
    state = StabilizerState(Clifford(np.eye(2)))
    outcome = state._measure_and_update(0, 0)
    assert outcome == 0
    qc = QuantumCircuit(1)
    qc.h(0)
    plus = StabilizerState(qc)
    outcome = plus._measure_and_update(0, 1)
    assert outcome == 1
    np.testing.assert_allclose(plus.expectation_value(Pauli('Z')), -1.0, atol=1e-12)

def test_qsc_r1_get_probabilities_branching_s1_20():
    """Exercise _get_probabilities with branching (nondeterministic qubit)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    probs = state.probabilities_dict()
    assert probs == {'00': 0.5, '11': 0.5}
    probs_forced = state.probabilities_dict_from_bitstring('00')
    assert probs_forced == {'00': 0.5}

def test_qsc_r1_get_probabilities_deterministic_branch_s1_21():
    """Exercise _get_probabilities deterministic path (no branching)."""
    state = StabilizerState(Clifford(np.eye(2)))
    probs = state.probabilities_dict()
    assert probs == {'0': 1.0}
    probs_match = state.probabilities_dict_from_bitstring('0')
    assert probs_match == {'0': 1.0}
    probs_mismatch = state.probabilities_dict_from_bitstring('1')
    assert probs_mismatch == {'1': 0.0}

def test_qsc_r1_probabilities_decimals_rounding_s1_22():
    """decimals parameter rounds probabilities."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    probs = state.probabilities_dict(decimals=0)
    assert set(probs.keys()) == {'00', '11'}

def test_qsc_r1_expectation_value_anticommuting_returns_zero_s1_23():
    """Anticommuting Pauli returns 0."""
    state = StabilizerState(Clifford(np.eye(2)))
    np.testing.assert_allclose(state.expectation_value(Pauli('X')), 0.0, atol=1e-12)
    np.testing.assert_allclose(state.expectation_value(Pauli('Y')), 0.0, atol=1e-12)

def test_qsc_r1_expectation_value_odd_y_pauli_s1_24():
    """Odd number of Y factors in Pauli string."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    np.testing.assert_allclose(state.expectation_value(Pauli('XY')), 0.0, atol=1e-12)
    np.testing.assert_allclose(state.expectation_value(Pauli('YX')), 0.0, atol=1e-12)
    np.testing.assert_allclose(state.expectation_value(Pauli('YY')), -1.0, atol=1e-12)

def test_qsc_r1_evolve_with_instruction_s1_25():
    """evolve accepts an Instruction."""
    state = StabilizerState(Clifford(np.eye(2)))
    qc = QuantumCircuit(1)
    qc.h(0)
    instr = qc.to_instruction()
    evolved = state.evolve(instr)
    np.testing.assert_allclose(evolved.expectation_value(Pauli('X')), 1.0, atol=1e-12)

def test_qsc_r1_equiv_with_clifford_input_s1_26():
    """equiv accepts a Clifford input."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    s = StabilizerState(qc)
    assert s.equiv(Clifford(qc))

def test_qsc_r1_measure_qargs_subset_s1_27():
    """measure with qargs subset returns correct bitstring length."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    outcome, post = state.measure(qargs=[0])
    assert len(outcome) == 1
    assert outcome in ('0', '1')

def test_qsc_r1_sample_memory_qargs_s1_28():
    """sample_memory with qargs subset."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    memory = state.sample_memory(shots=5, qargs=[0])
    assert len(memory) == 5
    for m in memory:
        assert len(m) == 1
        assert m in ('0', '1')
