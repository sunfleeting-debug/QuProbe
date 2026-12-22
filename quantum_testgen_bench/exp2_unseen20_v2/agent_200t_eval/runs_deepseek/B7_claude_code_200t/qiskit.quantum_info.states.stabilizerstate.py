"""Tests for qiskit.quantum_info.states.stabilizerstate.StabilizerState."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, XGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import (
    Clifford,
    Operator,
    Pauli,
    PauliList,
    SparsePauliOp,
    StabilizerState,
    Statevector,
)
from qiskit.quantum_info.operators.symplectic.clifford_circuits import _append_x
from qiskit.quantum_info.states.stabilizerstate import StabilizerState as DirectStabilizerState


def bell_circuit(n=2):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(1, n):
        qc.cx(i - 1, i)
    return qc


def ghz():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    return StabilizerState(qc)


class TestInit:
    def test_from_quantum_circuit(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        state = StabilizerState(qc)
        assert isinstance(state, DirectStabilizerState)
        assert state.num_qubits == 2
        assert state.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_from_clifford(self):
        cliff = Clifford(QuantumCircuit(1))
        state = StabilizerState(cliff)
        assert state.probabilities_dict() == {"0": 1.0}
        assert state.clifford == cliff

    def test_from_clifford_validate_false(self):
        cliff = Clifford(QuantumCircuit(1))
        state = StabilizerState(cliff, validate=False)
        assert state.is_valid()

    def test_from_instruction(self):
        state = StabilizerState(HGate())
        assert state.probabilities_dict() == {"0": 0.5, "1": 0.5}

    def test_from_pauli_paulis(self):
        assert StabilizerState(Pauli("I")).probabilities_dict() == {"0": 1.0}
        assert StabilizerState(Pauli("Z")).probabilities_dict() == {"0": 1.0}
        assert StabilizerState(Pauli("-Z")).probabilities_dict() == {"0": 1.0}
        assert StabilizerState(Pauli("X")).probabilities_dict() == {"1": 1.0}
        assert StabilizerState(Pauli("Y")).probabilities_dict() == {"1": 1.0}
        assert StabilizerState(Pauli("-X")).probabilities_dict() == {"1": 1.0}
        assert StabilizerState(Pauli("iX")).probabilities_dict() == {"1": 1.0}
        assert StabilizerState(Pauli("-iY")).probabilities_dict() == {"1": 1.0}

    def test_from_stabilizer_state_copy(self):
        s = StabilizerState(QuantumCircuit(2))
        s2 = StabilizerState(s)
        assert s2 == s
        assert s2.clifford is s.clifford or s2.clifford == s.clifford

    def test_invalid_data(self):
        with pytest.raises(QiskitError):
            StabilizerState("junk")
        with pytest.raises(QiskitError):
            StabilizerState("ZZZZ")

    def test_validate_flag_is_passed_through(self):
        # validate is forwarded to Clifford; a non-bool truthy value does not raise
        state = StabilizerState(QuantumCircuit(1), validate="truthy")
        assert state.is_valid()

    def test_bad_type(self):
        with pytest.raises(TypeError):
            StabilizerState(123)


class TestFromStabilizerList:
    def test_doc_example(self):
        st = StabilizerState.from_stabilizer_list(["ZXX", "-XYX", "+ZYY"])
        assert st.num_qubits == 3
        probs = st.probabilities_dict()
        assert set(probs.keys()) == {"010", "110", "001", "101"}
        assert all(abs(v - 0.25) < 1e-12 for v in probs.values())
        assert sum(probs.values()) == pytest.approx(1.0)

    def test_simple_bell(self):
        st = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        assert st == StabilizerState(bell_circuit())
        assert st.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_tuple_input(self):
        st = StabilizerState.from_stabilizer_list(("XX", "ZZ"))
        assert st.probabilities_dict() == {"00": 0.5, "11": 0.5}

    def test_redundant_disallowed(self):
        with pytest.raises(QiskitError):
            StabilizerState.from_stabilizer_list(["ZI", "IZ", "ZZ"])

    def test_redundant_allowed(self):
        st = StabilizerState.from_stabilizer_list(["ZI", "IZ", "ZZ"], allow_redundant=True)
        assert st.probabilities_dict() == {"00": 1.0}
        assert st.is_valid()

    def test_underconstrained_disallowed(self):
        with pytest.raises(QiskitError):
            StabilizerState.from_stabilizer_list(["ZZ"])
        with pytest.raises(QiskitError):
            StabilizerState.from_stabilizer_list(["ZZZ", "III"])

    def test_underconstrained_two_qubits_allowed(self):
        st = StabilizerState.from_stabilizer_list(["ZZ"], allow_underconstrained=True)
        assert st.num_qubits == 2
        assert st.is_valid()

    def test_underconstrained_allowed(self):
        st = StabilizerState.from_stabilizer_list(["Z"], allow_underconstrained=True)
        assert st.num_qubits == 1
        assert st.is_valid()

    def test_non_commuting(self):
        with pytest.raises(QiskitError):
            StabilizerState.from_stabilizer_list(["X", "Z"])

    def test_invalid_label(self):
        with pytest.raises(QiskitError):
            StabilizerState.from_stabilizer_list(["A"])

    def test_empty(self):
        with pytest.raises(QiskitError):
            StabilizerState.from_stabilizer_list([])


class TestBasicProperties:
    def test_eq(self):
        a = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        b = StabilizerState.from_stabilizer_list(["XX", "-ZZ"])
        c = StabilizerState.from_stabilizer_list(["-YY", "XX"])
        assert a == a
        assert not (a == b)
        assert a != b
        assert not (a == c)

    def test_eq_depends_on_generator_ordering(self):
        a = StabilizerState.from_stabilizer_list(["ZI", "IZ", "ZZ"], allow_redundant=True)
        b = StabilizerState(QuantumCircuit(2))
        # __eq__ compares generator rows element-wise, so ordering matters
        assert a != b
        # but they generate the same stabilizer group
        assert a.equiv(b)
        assert a.probabilities_dict() == b.probabilities_dict()

    def test_eq_different_qubit_counts_raises(self):
        a = StabilizerState(QuantumCircuit(1))
        b = StabilizerState(QuantumCircuit(2))
        with pytest.raises(ValueError):
            _ = a == b

    def test_eq_non_state_raises(self):
        a = StabilizerState(QuantumCircuit(1))
        with pytest.raises(AttributeError):
            _ = a == 5

    def test_repr(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        st = StabilizerState(qc)
        text = repr(st)
        assert text.startswith("StabilizerState(")
        assert "+XX" in text and "+ZZ" in text

    def test_clifford_property(self):
        st = StabilizerState(QuantumCircuit(1))
        assert isinstance(st.clifford, Clifford)
        assert st.clifford == Clifford(QuantumCircuit(1))

    def test_num_qubits_and_op_shape(self):
        a = StabilizerState(QuantumCircuit(3))
        assert a.num_qubits == 3
        assert a.clifford.num_qubits == 3
        # StabilizerState initializes with no left dimensions (state, not operator)
        assert a._op_shape.shape == (1, 8)
        assert a.dim == 1
        assert a.dims() == ()
        assert a.to_operator().dim == (8, 8)

    def test_is_valid(self):
        s = StabilizerState(QuantumCircuit(1))
        assert s.is_valid()
        s.clifford.destab[0][0] = False
        assert not s.is_valid()

    def test_is_valid_duplicate_stabilizer(self):
        s = StabilizerState(QuantumCircuit(1))
        s.clifford.stab[0] = s.clifford.destab[0].copy()
        assert not s.is_valid()

    def test_is_valid_phase_flip_still_valid(self):
        s = StabilizerState(QuantumCircuit(1))
        s.clifford.phase[0] = 1
        assert s.is_valid()

    def test_add_not_implemented(self):
        s = StabilizerState(QuantumCircuit(1))
        with pytest.raises(NotImplementedError):
            s._add(s)

    def test_multiply_not_implemented(self):
        s = StabilizerState(QuantumCircuit(1))
        with pytest.raises(NotImplementedError):
            s._multiply(2)

    def test_trace(self):
        s = StabilizerState(QuantumCircuit(1))
        assert s.trace() == 1.0
        assert isinstance(s.trace(), float)

    def test_trace_invalid_state(self):
        s = StabilizerState(QuantumCircuit(1))
        s.clifford.destab[0][0] = False
        with pytest.raises(QiskitError):
            s.trace()

    def test_purity(self):
        s = StabilizerState(QuantumCircuit(1))
        assert s.purity() == 1.0
        assert isinstance(s.purity(), float)

    def test_purity_invalid_state(self):
        s = StabilizerState(QuantumCircuit(1))
        s.clifford.destab[0][0] = False
        with pytest.raises(QiskitError):
            s.purity()

    def test_copy_is_independent(self):
        st = StabilizerState(QuantumCircuit(1))
        cp = st.copy()
        assert cp == st
        cp._measure_and_update(0, 1)
        # original remains |0>
        assert st.probabilities_dict() == {"0": 1.0}


class TestToOperator:
    def test_bell(self):
        qc = bell_circuit()
        st = StabilizerState(qc)
        op = st.to_operator()
        assert isinstance(op, Operator)
        assert op.dim == (4, 4)
        expected = Statevector(qc).data
        assert np.allclose(op.data[:, 0], expected)

    def test_single_qubit_phase(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.s(0)
        st = StabilizerState(qc)
        op = st.to_operator()
        assert np.allclose(op.data[:, 0], Statevector(qc).data)


class TestConjugate:
    def test_conjugate_phase_state(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        qc.s(0)
        st = StabilizerState(qc)
        conj = st.conjugate()
        assert repr(st) == "StabilizerState(['+Y'])"
        assert repr(conj) == "StabilizerState(['-Y'])"
        assert conj is not st
        assert conj != st
        assert conj.probabilities_dict() == {"0": 0.5, "1": 0.5}

    def test_conjugate_involution(self):
        st = StabilizerState(bell_circuit(2))
        assert st.conjugate().conjugate() == st

    def test_conjugate_does_not_mutate(self):
        st = StabilizerState(bell_circuit(2))
        before = repr(st)
        _ = st.conjugate()
        assert repr(st) == before

    def test_conjugate_of_x_equals_minus_x(self):
        st = StabilizerState(Pauli("X"))
        conj = st.conjugate()
        assert conj == StabilizerState(Pauli("-X"))


class TestTensorExpand:
    def test_tensor(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        qc.h(1)
        s = StabilizerState(qc)
        t = StabilizerState(Pauli("Z"))
        prod = s.tensor(t)
        assert prod.clifford.num_qubits == 3
        assert prod.probabilities_dict() == {"010": 0.5, "110": 0.5}
        rejected = np.kron(Statevector(qc).data, Statevector.from_label("0").data)
        assert np.allclose(prod.to_operator().data[:, 0], rejected)

    def test_expand(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        qc.h(1)
        s = StabilizerState(qc)
        t = StabilizerState(Pauli("Z"))
        prod = s.expand(t)
        assert prod.probabilities_dict() == {"001": 0.5, "011": 0.5}
        expected = np.kron(Statevector.from_label("0").data, Statevector(qc).data)
        assert np.allclose(prod.to_operator().data[:, 0], expected)

    def test_tensor_with_pauli_coerced(self):
        s = StabilizerState(QuantumCircuit(1))
        res = s.tensor(Pauli("X"))
        assert res.probabilities_dict() == {"01": 1.0}

    def test_expand_with_pauli_coerced(self):
        s = StabilizerState(QuantumCircuit(1))
        res = s.expand(Pauli("X"))
        assert res.probabilities_dict() == {"10": 1.0}

    def test_tensor_with_circuit_coerced(self):
        s = StabilizerState(QuantumCircuit(1))
        res = s.tensor(bell_circuit(2))
        assert res.clifford.num_qubits == 3
        assert set(res.probabilities_dict()) == {"000", "011"}

    def test_expand_with_circuit_coerced(self):
        s = StabilizerState(QuantumCircuit(1))
        res = s.expand(bell_circuit(2))
        assert res.clifford.num_qubits == 3
        assert set(res.probabilities_dict()) == {"000", "110"}

    def test_tensor_does_not_mutate(self):
        st = StabilizerState(bell_circuit(2))
        before = repr(st)
        _ = st.tensor(st)
        assert repr(st) == before

    def test_tensor_self(self):
        s = StabilizerState(QuantumCircuit(1))
        t = s.tensor(s)
        assert t.clifford.num_qubits == 2
        assert t.probabilities_dict() == {"00": 1.0}


class TestEvolve:
    def test_evolve_circuit(self):
        qc = bell_circuit(2)
        s = StabilizerState(qc)
        gate_qc = QuantumCircuit(2)
        gate_qc.x(0)
        gate_qc.z(1)
        evolved = s.evolve(gate_qc)
        gate = Clifford(gate_qc)
        assert evolved == StabilizerState(qc).evolve(gate)
        # X(0)Z(1) maps 00 -> 10, 11 -> 01
        assert set(evolved.probabilities_dict()) == {"10", "01"}

    def test_evolve_matches_statevector(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        qc2 = QuantumCircuit(2)
        qc2.h(0)
        qc2.s(1)
        qc2.cx(1, 0)
        st = StabilizerState(qc).evolve(qc2)
        sv = Statevector(qc).evolve(qc2)
        assert np.allclose(np.abs(st.to_operator().data[:, 0]), np.abs(sv.data))

    def test_evolve_qargs(self):
        qc = bell_circuit(2)
        qc2 = QuantumCircuit(1)
        qc2.h(0)
        qc2.s(0)
        st = StabilizerState(qc).evolve(qc2, qargs=[1])
        sv = Statevector(qc).evolve(qc2, qargs=[1])
        assert np.allclose(np.abs(st.to_operator().data[:, 0]), np.abs(sv.data))

    def test_evolve_stabilizer_state(self):
        s = StabilizerState(bell_circuit(2))
        evolved = s.evolve(StabilizerState(Pauli("X")), qargs=[0])
        assert isinstance(evolved, StabilizerState)
        assert evolved.num_qubits == 2

    def test_evolve_instruction(self):
        s = StabilizerState(QuantumCircuit(1))
        evolved = s.evolve(HGate())
        assert evolved.probabilities_dict() == {"0": 0.5, "1": 0.5}

    def test_evolve_dimension_mismatch(self):
        s = StabilizerState(bell_circuit(2))
        with pytest.raises(QiskitError):
            s.evolve(Pauli("X"))

    def test_evolve_does_not_mutate_bell(self):
        qc = bell_circuit(2)
        s = StabilizerState(qc)
        _ = s.evolve(Pauli("X"), qargs=[0])
        assert s == StabilizerState(qc)


class TestExpectationValue:
    def test_pauli_values(self):
        s = StabilizerState(bell_circuit(2))
        assert s.expectation_value(Pauli("ZZ")) == 1
        assert s.expectation_value(Pauli("XX")) == 1
        assert s.expectation_value(Pauli("YY")) == -1
        assert s.expectation_value(Pauli("ZI")) == 0
        assert s.expectation_value(Pauli("II")) == 1

    def test_pauli_phases(self):
        s = StabilizerState(bell_circuit(2))
        val = s.expectation_value(Pauli("iZZ"))
        assert complex(val) == 1j
        assert complex(s.expectation_value(Pauli("-ZZ"))) == -1
        assert complex(s.expectation_value(Pauli("-iZZ"))) == -1j

    def test_single_qubit_states(self):
        s0 = StabilizerState(QuantumCircuit(1))
        assert s0.expectation_value(Pauli("Z")) == 1
        assert s0.expectation_value(Pauli("X")) == 0
        assert s0.expectation_value(Pauli("Y")) == 0
        qc = QuantumCircuit(1)
        qc.x(0)
        s1 = StabilizerState(qc)
        assert s1.expectation_value(Pauli("Z")) == -1

    def test_qargs(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        s = StabilizerState(qc)
        assert s.expectation_value(Pauli("Z"), qargs=[0]) == -1
        assert s.expectation_value(Pauli("Z"), qargs=[1]) == 1

    def test_sparse_pauli_op(self):
        s = StabilizerState(bell_circuit(2))
        op = SparsePauliOp(["ZZ", "XX", "ZI"], [1, 2, 3])
        assert complex(s.expectation_value(op)) == 3

    def test_sparse_pauli_op_complex_coeffs(self):
        s = StabilizerState(bell_circuit(2))
        op = SparsePauliOp(["ZZ", "XX"], [1j, 2])
        assert complex(s.expectation_value(op)) == 2 + 1j

    def test_sparse_pauli_qargs(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        s = StabilizerState(qc)
        op = SparsePauliOp(["Z", "I"])
        assert complex(s.expectation_value(op, [1])) == 2

    def test_invalid_oper(self):
        s = StabilizerState(bell_circuit(2))
        with pytest.raises(QiskitError):
            s.expectation_value("bad")

    def test_internal_non_pauli_error(self):
        s = StabilizerState(bell_circuit(2))
        with pytest.raises(QiskitError):
            s._expectation_value_pauli("X")

    def test_qargs_out_of_bounds(self):
        s = StabilizerState(bell_circuit(2))
        with pytest.raises(IndexError):
            s.expectation_value(Pauli("Z"), qargs=[5])


class TestEquiv:
    def test_equiv_same(self):
        s = StabilizerState(bell_circuit(2))
        assert s.equiv(s)

    def test_equiv_same_group(self):
        a = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        b = StabilizerState.from_stabilizer_list(["-YY", "XX"])
        assert a.equiv(b)

    def test_equiv_different_sign(self):
        a = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        b = StabilizerState.from_stabilizer_list(["XX", "-ZZ"])
        assert not a.equiv(b)

    def test_equiv_different_qubit_count(self):
        a = StabilizerState(QuantumCircuit(1))
        b = StabilizerState(QuantumCircuit(2))
        assert not a.equiv(b)

    def test_equiv_with_clifford(self):
        qc = bell_circuit(2)
        s = StabilizerState(qc)
        assert s.equiv(Clifford(qc))
        assert s.equiv(qc)

    def test_equiv_with_pauli(self):
        s = StabilizerState(QuantumCircuit(1))
        assert s.equiv(Pauli("Z"))
        assert not s.equiv(Pauli("X"))

    def test_equiv_invalid_string_returns_false(self):
        s = StabilizerState(QuantumCircuit(1))
        assert s.equiv("abc") is False

    def test_equiv_weird_input_raises_type_error(self):
        s = StabilizerState(QuantumCircuit(1))
        with pytest.raises(TypeError):
            s.equiv(5)


class TestProbabilities:
    def test_bell_probs(self):
        s = StabilizerState(bell_circuit(2))
        assert s.probabilities_dict() == {"00": 0.5, "11": 0.5}
        np.testing.assert_allclose(s.probabilities(), [0.5, 0.0, 0.0, 0.5])

    def test_uniform_two_qubits(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.h(1)
        s = StabilizerState(qc)
        d = s.probabilities_dict()
        assert set(d.keys()) == {"00", "10", "01", "11"}
        assert all(v == pytest.approx(0.25) for v in d.values())
        np.testing.assert_allclose(s.probabilities(), [0.25] * 4)

    def test_qargs_subset(self):
        s = ghz()
        assert s.probabilities_dict(qargs=[0, 2]) == {"00": 0.5, "11": 0.5}
        np.testing.assert_allclose(s.probabilities(qargs=[0, 2]), [0.5, 0.0, 0.0, 0.5])

    def test_qargs_order_matters(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        s = StabilizerState(qc)
        assert s.probabilities_dict(qargs=[0, 1]) == {"01": 1.0}
        assert s.probabilities_dict(qargs=[1, 0]) == {"10": 1.0}
        np.testing.assert_allclose(s.probabilities(qargs=[1, 0]), [0.0, 0.0, 1.0, 0.0])

    def test_qargs_tuple(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        s = StabilizerState(qc)
        assert s.probabilities_dict(qargs=(0, 1)) == {"01": 1.0}

    def test_single_qubit_zero_state(self):
        s = StabilizerState(QuantumCircuit(1))
        assert s.probabilities_dict() == {"0": 1.0}
        np.testing.assert_allclose(s.probabilities(), [1.0, 0.0])

    def test_three_qubit_uniform_rounding(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.h(1)
        qc.h(2)
        s = StabilizerState(qc)
        d = s.probabilities_dict(decimals=2)
        assert all(v == 0.12 for v in d.values())
        np.testing.assert_allclose(s.probabilities(decimals=2), [0.12] * 8)

    def test_probabilities_dict_empty_qargs(self):
        s = StabilizerState(bell_circuit(2))
        assert s.probabilities_dict(qargs=[]) == {"": 1.0}

    def test_probabilities_empty_qargs_raises(self):
        s = StabilizerState(bell_circuit(2))
        with pytest.raises(ValueError):
            s.probabilities(qargs=[])

    def test_probabilities_return_dtype(self):
        s = StabilizerState(bell_circuit(2))
        assert s.probabilities().dtype == np.float64


class TestProbabilitiesFromBitstring:
    def test_bell_targets(self):
        s = StabilizerState(bell_circuit(2))
        assert s.probabilities_dict_from_bitstring("00") == {"00": 0.5}
        assert s.probabilities_dict_from_bitstring("11") == {"11": 0.5}
        assert s.probabilities_dict_from_bitstring("01") == {"01": 0}

    def test_mixed_deterministic_random(self):
        qc = QuantumCircuit(3)
        qc.x(0)
        qc.h(1)
        qc.cx(1, 2)
        s = StabilizerState(qc)
        assert s.probabilities_dict_from_bitstring("001") == {"001": 0.5}
        assert s.probabilities_dict_from_bitstring("111") == {"111": 0.5}
        assert s.probabilities_dict_from_bitstring("000") == {"000": 0.0}
        assert s.probabilities_dict_from_bitstring("100") == {"100": 0}

    def test_with_qargs(self):
        s = ghz()
        assert s.probabilities_dict_from_bitstring("00", qargs=[0, 2]) == {"00": 0.5}
        assert s.probabilities_dict_from_bitstring("01", qargs=[0, 2]) == {"01": 0}
        assert s.probabilities_dict_from_bitstring("101") == {"101": 0}

    def test_with_decimals(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.h(1)
        qc.h(2)
        s = StabilizerState(qc)
        assert s.probabilities_dict_from_bitstring("000", decimals=2) == {"000": 0.12}
        assert s.probabilities_dict_from_bitstring("000", decimals=1) == {"000": 0.1}

    def test_empty_qargs(self):
        s = StabilizerState(bell_circuit(2))
        assert s.probabilities_dict_from_bitstring("", qargs=[]) == {"": 1.0}


class TestReset:
    def test_reset_all(self):
        s = ghz()
        r = s.reset()
        assert r == StabilizerState(QuantumCircuit(3))
        assert r.probabilities_dict() == {"000": 1.0}
        # original unchanged
        assert s == ghz()

    def test_reset_all_bell(self):
        s = StabilizerState(bell_circuit(2))
        r = s.reset()
        assert r.probabilities_dict() == {"00": 1.0}

    def test_reset_subsystem(self):
        s = StabilizerState(bell_circuit(2))
        s.seed(123)
        r = s.reset([0])
        d = r.probabilities_dict()
        # reset qubit 0 (rightmost bit) to |0>; qubit 1 keeps its correlated outcome
        assert len(d) == 1
        key = next(iter(d))
        assert key in ("00", "10")
        assert key[-1] == "0"
        assert r.expectation_value(Pauli("Z"), qargs=[0]) == 1

    def test_reset_subsystem_deterministic_result(self):
        s = ghz()
        s.seed(1)
        r = s.reset([1])
        d = r.probabilities_dict()
        assert len(d) == 1
        key = next(iter(d))
        assert key[1] == "0"
        assert r.expectation_value(Pauli("Z"), qargs=[1]) == 1

    def test_reset_determinism_with_seed(self):
        s = StabilizerState(bell_circuit(2))
        s.seed(42)
        r1 = s.reset([0])
        s.seed(42)
        r2 = s.reset([0])
        assert repr(r1) == repr(r2)
        assert r1 == r2

    def test_reset_does_not_mutate(self):
        s = StabilizerState(bell_circuit(2))
        before = repr(s)
        s.seed(1)
        _ = s.reset([0])
        _ = s.reset()
        assert repr(s) == before

    def test_reset_on_one_state(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        s = StabilizerState(qc)
        s.seed(42)
        r = s.reset([0])
        assert r.probabilities_dict() == {"00": 1.0}


class TestMeasure:
    def test_bell_measure(self):
        qc = bell_circuit(2)
        s = StabilizerState(qc)
        s.seed(7)
        outcome, post = s.measure()
        assert outcome in ("00", "11")
        assert post.probabilities_dict() == {outcome: 1.0}

    def test_measure_qargs(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        s = StabilizerState(qc)
        assert s.measure([0, 1])[0] == "01"
        assert s.measure([1, 0])[0] == "10"

    def test_measure_single_qarg(self):
        s = StabilizerState(bell_circuit(2))
        s.seed(7)
        outcome, post = s.measure([0])
        assert outcome in ("0", "1")
        assert post.num_qubits == 2

    def test_measure_deterministic_zero_and_one(self):
        s0 = StabilizerState(QuantumCircuit(1))
        assert s0.measure()[0] == "0"
        qc = QuantumCircuit(1)
        qc.x(0)
        s1 = StabilizerState(qc)
        outcome, post = s1.measure()
        assert outcome == "1"
        assert post.probabilities_dict() == {"1": 1.0}

    def test_measure_ghz(self):
        s = ghz()
        for seed in range(4):
            s.seed(seed)
            outcome, post = s.measure()
            assert outcome in ("000", "111")
            assert post.probabilities_dict() == {outcome: 1.0}

    def test_measure_does_not_mutate(self):
        s = StabilizerState(bell_circuit(2))
        before = repr(s)
        s.seed(1)
        _, post = s.measure()
        assert repr(s) == before
        assert post is not s

    def test_measure_deterministic_does_not_mutate(self):
        qc = QuantumCircuit(3)
        qc.x(0)
        qc.x(2)
        s = StabilizerState(qc)
        outcome, post = s.measure()
        assert outcome == "101"
        assert repr(s) == repr(post)


class TestSampleMemory:
    def test_sample_memory(self):
        s = StabilizerState(bell_circuit(2))
        s.seed(3)
        mem = s.sample_memory(10)
        assert isinstance(mem, list)
        assert len(mem) == 10
        assert set(mem) <= {"00", "11"}

    def test_sample_memory_zero_shots(self):
        s = StabilizerState(QuantumCircuit(1))
        s.seed(1)
        assert s.sample_memory(0) == []

    def test_sample_memory_qargs(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        s = StabilizerState(qc)
        s.seed(1)
        assert s.sample_memory(3, [0]) == ["1", "1", "1"]
        assert s.sample_memory(2, [0, 1]) == ["01", "01"]

    def test_sample_memory_seeded_reproducible(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.h(1)
        s = StabilizerState(qc)
        s.seed(11)
        m1 = s.sample_memory(6)
        s.seed(11)
        m2 = s.sample_memory(6)
        assert m1 == m2
        assert all(len(x) == 2 for x in m1)

    def test_sample_memory_deterministic_state(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        s = StabilizerState(qc)
        s.seed(5)
        assert s.sample_memory(4) == ["01"] * 4

    def test_sample_memory_does_not_mutate(self):
        s = StabilizerState(bell_circuit(2))
        before = repr(s)
        s.seed(1)
        _ = s.sample_memory(5)
        assert repr(s) == before


class TestInternalHelpers:
    def test_phase_exponent_values(self):
        assert StabilizerState._phase_exponent(0, 0, 0, 0) == 0
        assert StabilizerState._phase_exponent(1, 0, 0, 0) == 0
        assert StabilizerState._phase_exponent(0, 1, 0, 0) == 0
        assert StabilizerState._phase_exponent(1, 0, 1, 0) == 0
        assert StabilizerState._phase_exponent(0, 1, 0, 1) == 0
        assert StabilizerState._phase_exponent(1, 0, 0, 1) == 3
        assert StabilizerState._phase_exponent(0, 1, 1, 1) == 3
        assert StabilizerState._phase_exponent(1, 1, 0, 1) == 1
        assert StabilizerState._phase_exponent(0, 1, 1, 0) == 1

    def test_phase_exponent_invalid(self):
        with pytest.raises(QiskitError):
            StabilizerState._phase_exponent(0, 1, 2, 0)

    def test_rowsum_identity(self):
        out, phase = StabilizerState._rowsum(Pauli("I"), 0, Pauli("Z"), 0)
        assert out.to_label() == "Z"
        assert phase == 0

    def test_rowsum_cancels(self):
        out, phase = StabilizerState._rowsum(Pauli("Z"), 0, Pauli("Z"), 0)
        x = out.x.tolist()
        z = out.z.tolist()
        assert x == [False] and z == [False]
        assert phase == 0

    def test_rowsum_phases(self):
        out, phase = StabilizerState._rowsum(Pauli("Z"), 0, Pauli("Z"), 1)
        assert phase == 1
        out, phase = StabilizerState._rowsum(Pauli("Z"), 1, Pauli("Z"), 1)
        assert phase == 0

    def test_rowsum_invalid(self):
        with pytest.raises(QiskitError):
            StabilizerState._rowsum(Pauli("Z"), 0, Pauli("X"), 0)
        with pytest.raises(QiskitError):
            StabilizerState._rowsum(Pauli("X"), 0, Pauli("Z"), 0)

    def test_rowsum_multi_qubit(self):
        out, phase = StabilizerState._rowsum(Pauli("ZI"), 0, Pauli("IZ"), 0)
        assert out.x.tolist() == [False, False]
        assert out.z.tolist() == [True, True]
        assert phase == 0

    def test_rowsum_nondeterministic(self):
        st = StabilizerState(QuantumCircuit(2))
        cl = st.clifford
        StabilizerState._rowsum_nondeterministic(cl, 0, 1)
        assert cl.x[0].tolist() == [True, True]
        assert cl.z[0].tolist() == [False, False]
        assert cl.phase[0] == 0

    def test_rowsum_deterministic(self):
        qc = QuantumCircuit(1)
        qc.x(0)
        st = StabilizerState(qc)
        aux = StabilizerState._rowsum_deterministic(st.clifford, Pauli("I"), 1)
        assert aux.x.tolist() == [False]
        assert aux.z.tolist() == [True]
        assert aux.phase == 1

    def test_measure_and_update_deterministic_zero(self):
        st = StabilizerState(QuantumCircuit(1))
        outcome = st._measure_and_update(0, 1)
        assert outcome == 0
        assert st.probabilities_dict() == {"0": 1.0}

    def test_measure_and_update_deterministic_one(self):
        qc = QuantumCircuit(1)
        qc.x(0)
        st = StabilizerState(qc)
        outcome = st._measure_and_update(0, 0)
        assert outcome == 1
        assert st.probabilities_dict() == {"1": 1.0}

    def test_measure_and_update_random(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        st0 = StabilizerState(qc)
        out0 = st0._measure_and_update(0, 0)
        assert out0 == 0
        assert st0.probabilities_dict() == {"0": 1.0}
        st1 = StabilizerState(qc)
        out1 = st1._measure_and_update(0, 1)
        assert out1 == 1
        assert st1.probabilities_dict() == {"1": 1.0}

    def test_measure_and_update_bell(self):
        qc = bell_circuit(2)
        st0 = StabilizerState(qc)
        out0 = st0._measure_and_update(0, 0)
        assert out0 == 0
        assert st0.probabilities_dict() == {"00": 1.0}
        st1 = StabilizerState(qc)
        out1 = st1._measure_and_update(0, 1)
        assert out1 == 1
        assert st1.probabilities_dict() == {"11": 1.0}

    def test_get_probabilities_dict_direct(self):
        s = StabilizerState(bell_circuit(2))
        result = s._get_probabilities_dict()
        assert result == {"00": 0.5, "11": 0.5}

    def test_append_x_helper_consistency(self):
        # _append_x is the helper used by reset; ensure import and effect on a Clifford
        st = StabilizerState(QuantumCircuit(1))
        _append_x(st.clifford, 0)
        assert st.probabilities_dict() == {"1": 1.0}


class TestAdditionalEdgeCases:
    def test_init_from_state_shares_data(self):
        s = StabilizerState(QuantumCircuit(1))
        s2 = StabilizerState(s)
        assert s2.clifford is s.clifford

    def test_equiv_commuting_but_different_state_returns_false(self):
        ground = StabilizerState(QuantumCircuit(2))
        bell = StabilizerState.from_stabilizer_list(["XX", "ZZ"])
        # stabilizers of |00> commute with those of Bell, but expectation != 1
        assert ground.equiv(bell) is False

    def test_equiv_different_sign_generator_returns_false(self):
        ground = StabilizerState(QuantumCircuit(2))
        flipped = StabilizerState.from_stabilizer_list(["-ZI", "IZ"])
        assert flipped.probabilities_dict() == {"10": 1.0}
        assert ground.equiv(flipped) is False

    def test_tensor_invalid_string_raises(self):
        s = StabilizerState(QuantumCircuit(1))
        with pytest.raises(QiskitError):
            s.tensor("not-valid")
        with pytest.raises(QiskitError):
            s.expand("not-valid")

    def test_reset_phase_flip_outcome_branch(self):
        qc = QuantumCircuit(1)
        qc.h(0)
        s = StabilizerState(qc)
        # both random outcomes should reset to |0> (outcome 1 applies X)
        for seed in (0, 1, 2, 3):
            s.seed(seed)
            r = s.reset([0])
            assert r.probabilities_dict() == {"0": 1.0}
            assert r.expectation_value(Pauli("Z")) == 1

    def test_reset_measured_one_state(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        qc.x(1)
        s = StabilizerState(qc)
        s.seed(1)
        r = s.reset([0])
        assert r.probabilities_dict() == {"10": 1.0}

    def test_probabilities_qargs_range(self):
        s = StabilizerState(bell_circuit(2))
        assert s.probabilities_dict(qargs=range(2)) == {"00": 0.5, "11": 0.5}
        np.testing.assert_allclose(s.probabilities(qargs=range(2)), [0.5, 0.0, 0.0, 0.5])

    def test_sample_memory_qargs_entangled(self):
        s = StabilizerState(bell_circuit(2))
        s.seed(9)
        assert s.sample_memory(4, [0]) == ["0", "0", "0", "0"]
        s.seed(9)
        assert s.sample_memory(4, [1]) == ["0", "0", "0", "0"]

    def test_probabilities_dict_from_bitstring_zero_prob_branch(self):
        s = StabilizerState(bell_circuit(2))
        # deterministic on qubit? Bell is random on both, target selection only branches one path
        assert s.probabilities_dict_from_bitstring("01") == {"01": 0}
        assert s.probabilities_dict_from_bitstring("10") == {"10": 0}

    def test_probabilities_decimals_none_vs_int(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.h(1)
        s = StabilizerState(qc)
        raw = s.probabilities_dict()
        assert all(v == 0.25 for v in raw.values())
        rounded = s.probabilities_dict(decimals=1)
        assert all(v == 0.2 for v in rounded.values())

    def test_evolve_partial_qargs_matches_full_identity(self):
        s = StabilizerState(bell_circuit(2))
        gate = QuantumCircuit(1)
        gate.x(0)
        evolved = s.evolve(gate, qargs=[0])
        # X on first qubit maps 00->10 and 11->01
        assert set(evolved.probabilities_dict()) == {"10", "01"}

    def test_expectation_value_stabilizer_generators(self):
        s = StabilizerState.from_stabilizer_list(["ZXX", "-XYX", "+ZYY"])
        for label in ("ZXX", "-XYX", "+ZYY"):
            assert s.expectation_value(Pauli(label)) == 1

    def test_rowsum_deterministic_returns_new_pauli_unchanged_state(self):
        qc = QuantumCircuit(1)
        qc.x(0)
        st = StabilizerState(qc)
        before = repr(st)
        aux = StabilizerState._rowsum_deterministic(st.clifford, Pauli("I"), 0)
        assert repr(st) == before
        assert aux.to_label() == "X"

    def test_measure_and_update_deterministic_unchanged_clifford(self):
        qc = QuantumCircuit(1)
        qc.x(0)
        st = StabilizerState(qc)
        before = repr(st)
        assert st._measure_and_update(0, 1) == 1
        assert repr(st) == before
        assert st.probabilities_dict() == {"1": 1.0}

    def test_get_probabilities_dict_decimals_and_target(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.h(1)
        qc.h(2)
        s = StabilizerState(qc)
        assert s._get_probabilities_dict(decimals=1) == {
            "000": 0.1, "001": 0.1, "010": 0.1, "011": 0.1,
            "100": 0.1, "101": 0.1, "110": 0.1, "111": 0.1,
        }
        assert s._get_probabilities_dict(outcome_bitstring="101") == {"101": 0.125}


class TestFinalRefinements:
    def test_return_types_of_operations(self):
        s = StabilizerState(bell_circuit(2))
        assert isinstance(s.copy(), StabilizerState)
        assert isinstance(s.conjugate(), StabilizerState)
        assert isinstance(s.tensor(s), StabilizerState)
        assert isinstance(s.expand(s), StabilizerState)
        assert isinstance(s.evolve(s), StabilizerState)
        assert isinstance(s.reset(), StabilizerState)
        assert isinstance(s.to_operator(), Operator)

    def test_repr_exact_generated_states(self):
        assert repr(StabilizerState(QuantumCircuit(1))) == "StabilizerState(['+Z'])"
        qc = QuantumCircuit(1)
        qc.x(0)
        assert repr(StabilizerState(qc)) == "StabilizerState(['-Z'])"

    def test_from_stabilizer_list_both_flags(self):
        st = StabilizerState.from_stabilizer_list(
            ["ZZ", "ZZ"], allow_redundant=True, allow_underconstrained=True
        )
        assert st.is_valid()
        assert st.equiv(StabilizerState.from_stabilizer_list(["ZZ"], allow_underconstrained=True))

    def test_expectation_value_qargs_order(self):
        qc = QuantumCircuit(2)
        qc.x(0)
        s = StabilizerState(qc)
        assert s.probabilities_dict() == {"01": 1.0}
        # Pauli("ZI") has Z on its last tensor factor, placed on the last qarg.
        op = Pauli("ZI")
        assert s.expectation_value(op, qargs=[0, 1]) == 1  # Z lands on qubit 1 (|0>)
        assert s.expectation_value(op, qargs=[1, 0]) == -1  # Z lands on qubit 0 (|1>)
        assert s.expectation_value(Pauli("IZ"), qargs=[0, 1]) == -1

    def test_measure_seed_reproducible(self):
        s = StabilizerState(ghz())
        s.seed(5)
        out1, post1 = s.measure()
        s.seed(5)
        out2, post2 = s.measure()
        assert out1 == out2
        assert post1 == post2

    def test_reset_multi_qargs(self):
        s = StabilizerState(bell_circuit(2))
        s.seed(5)
        r = s.reset([0, 1])
        assert r.probabilities_dict() == {"00": 1.0}
        assert r.equiv(StabilizerState(QuantumCircuit(2)))
        assert r.is_valid()

    def test_probabilities_sums_to_one(self):
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.cx(0, 1)
        qc.cx(0, 2)
        s = StabilizerState(qc)
        assert sum(s.probabilities_dict().values()) == pytest.approx(1.0)
        assert s.probabilities().sum() == pytest.approx(1.0)
        assert sum(s.probabilities_dict(qargs=[0, 2]).values()) == pytest.approx(1.0)

    def test_probabilities_dict_from_bitstring_sums_subset(self):
        s = StabilizerState.from_stabilizer_list(
            ["ZZ", "ZZ"], allow_redundant=True, allow_underconstrained=True
        )
        # underconstrained 2-qubit state should have total prob 1 over 4 outcomes
        assert sum(s.probabilities_dict().values()) == pytest.approx(1.0)
        total = sum(
            s.probabilities_dict_from_bitstring(b).get(b, 0) for b in ("00", "01", "10", "11")
        )
        assert total == pytest.approx(1.0)

    def test_tensor_and_expand_are_not_commutative(self):
        a = StabilizerState(Pauli("X"))  # |1>
        b = StabilizerState(QuantumCircuit(1))  # |0>
        # Qiskit's string convention puts the first state on the leftmost bit
        assert a.tensor(b).probabilities_dict() == {"10": 1.0}
        assert a.expand(b).probabilities_dict() == {"01": 1.0}
        assert b.tensor(a) == a.expand(b)
        assert a.tensor(b) == b.expand(a)

    def test_internal_rowsum_nondeterministic_invalid(self):
        st = StabilizerState(QuantumCircuit(2))
        # row 0 and row 2 are X and Z on qubit 0 and do not commute -> invalid rowsum
        with pytest.raises(QiskitError):
            StabilizerState._rowsum_nondeterministic(st.clifford, 0, 2)
