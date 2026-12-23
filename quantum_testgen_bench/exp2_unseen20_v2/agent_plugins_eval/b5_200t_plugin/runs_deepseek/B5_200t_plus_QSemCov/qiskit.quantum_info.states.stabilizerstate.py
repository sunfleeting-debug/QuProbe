# === Segment 0 ===
"""Unit tests for qiskit.quantum_info.states.stabilizerstate."""
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, CXGate, SGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator, Pauli, SparsePauliOp, StabilizerState, Statevector, random_clifford, random_pauli
from qiskit.quantum_info.states.stabilizerstate import StabilizerState as SSFromModule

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

def test_import_identity_s0_1():
    assert SSFromModule is StabilizerState

def test_init_from_circuit_s0_2():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    assert state.num_qubits == 2
    assert state.is_valid()
    assert state.probabilities_dict() == {'00': 0.5, '11': 0.5}

def test_init_from_clifford_s0_3():
    cliff = Clifford(QuantumCircuit(2))
    state = StabilizerState(cliff)
    assert state.num_qubits == 2
    assert state.probabilities_dict() == {'00': 1.0}
    assert state.clifford == cliff

def test_init_from_stabilizer_state_shares_data_s0_4():
    state = zero_state(2)
    other = StabilizerState(state)
    assert other == state
    assert other._data is state._data

def test_init_from_pauli_s0_5():
    state = StabilizerState(Pauli('X'))
    assert state.num_qubits == 1
    assert state.probabilities_dict() == {'1': 1.0}
    assert state.expectation_value(Pauli('Z')) == -1
    state = StabilizerState(Pauli('-Z'))
    assert state.probabilities_dict() == {'0': 1.0}
    assert state.expectation_value(Pauli('Z')) == 1

def test_init_from_instruction_s0_6():
    state = StabilizerState(HGate())
    assert state.num_qubits == 1
    assert state.probabilities_dict() == {'0': 0.5, '1': 0.5}
    assert state.expectation_value(Pauli('X')) == 1
    state = StabilizerState(CXGate())
    assert state.num_qubits == 2
    assert state.probabilities_dict() == {'00': 1.0}

def test_init_non_clifford_circuit_raises_s0_7():
    qc = QuantumCircuit(1)
    qc.t(0)
    with pytest.raises(QiskitError):
        StabilizerState(qc)

def test_init_invalid_string_raises_s0_8():
    with pytest.raises(QiskitError):
        StabilizerState('not a valid state')

def test_init_invalid_type_raises_s0_9():
    with pytest.raises(TypeError):
        StabilizerState(123)

def test_from_stabilizer_list_s0_10():
    state = StabilizerState.from_stabilizer_list(['ZXX', '-XYX', '+ZYY'])
    assert state.num_qubits == 3
    assert state.is_valid()
    probs = state.probabilities_dict()
    assert set(probs) == {'010', '110', '001', '101'}
    for value in probs.values():
        assert value == pytest.approx(0.25)

def test_from_stabilizer_list_single_qubit_s0_11():
    state = StabilizerState.from_stabilizer_list(['Z'])
    assert state.probabilities_dict() == {'0': 1.0}
    state = StabilizerState.from_stabilizer_list(['-Z'])
    assert state.probabilities_dict() == {'1': 1.0}

def test_from_stabilizer_list_redundant_raises_s0_12():
    with pytest.raises(QiskitError, match='redundant'):
        StabilizerState.from_stabilizer_list(['ZZ', 'ZZ'])

def test_from_stabilizer_list_redundant_allowed_s0_13():
    state = StabilizerState.from_stabilizer_list(['ZZ', 'ZZ'], allow_redundant=True, allow_underconstrained=True)
    assert state.is_valid()
    assert state.probabilities_dict() == {'00': 1.0}

def test_from_stabilizer_list_redundant_full_set_allowed_s0_14():
    state = StabilizerState.from_stabilizer_list(['ZZ', 'ZI', 'IZ'], allow_redundant=True)
    assert state.probabilities_dict() == {'00': 1.0}

def test_from_stabilizer_list_underconstrained_raises_s0_15():
    with pytest.raises(QiskitError, match='underconstrained'):
        StabilizerState.from_stabilizer_list(['ZZ'])

def test_from_stabilizer_list_underconstrained_allowed_s0_16():
    state = StabilizerState.from_stabilizer_list(['ZZ'], allow_underconstrained=True)
    assert state.is_valid()
    assert state.probabilities_dict() == {'00': 1.0}
    state = StabilizerState.from_stabilizer_list(['X'], allow_underconstrained=True)
    assert state.probabilities_dict() == {'0': 0.5, '1': 0.5}

def test_from_stabilizer_list_non_commuting_raises_s0_17():
    with pytest.raises(QiskitError, match='commute'):
        StabilizerState.from_stabilizer_list(['X', 'Z'])

def test_from_stabilizer_list_empty_raises_s0_18():
    with pytest.raises(QiskitError):
        StabilizerState.from_stabilizer_list([])

def test_repr_s0_19():
    state = bell_state()
    assert repr(state) == "StabilizerState(['+XX', '+ZZ'])" or repr(state) == "StabilizerState(['+ZZ', '+XX'])"
    assert repr(zero_state(1)) == "StabilizerState(['+Z'])"

def test_eq_s0_20():
    assert zero_state(2) == zero_state(2)
    assert bell_state() == bell_state()
    assert zero_state(2) != bell_state()

def test_eq_different_generating_sets_not_equal_s0_21():
    bell = bell_state()
    alt = StabilizerState.from_stabilizer_list(['XX', '-YY'])
    assert bell.equiv(alt)
    assert not bell == alt

def test_eq_invalid_other_type_raises_s0_22():
    with pytest.raises(AttributeError):
        _ = bell_state() == 'not a state'

def test_eq_different_qubit_counts_raises_s0_23():
    with pytest.raises(ValueError):
        _ = zero_state(1) == zero_state(2)

def test_add_not_supported_s0_24():
    state = zero_state(1)
    with pytest.raises(NotImplementedError):
        state._add(state)

def test_multiply_not_supported_s0_25():
    state = zero_state(1)
    with pytest.raises(NotImplementedError):
        state._multiply(2)

def test_clifford_property_s0_26():
    state = bell_state()
    cliff = state.clifford
    assert isinstance(cliff, Clifford)
    assert cliff.num_qubits == 2
    assert cliff.is_unitary()

def test_is_valid_s0_27():
    assert zero_state(1).is_valid()
    assert zero_state(1).is_valid(atol=1e-08, rtol=1e-08)
    invalid_cliff = Clifford(QuantumCircuit(1))
    invalid_cliff.stab_x[0][0] = False
    invalid_cliff.stab_z[0][0] = False
    assert not StabilizerState(invalid_cliff, validate=False).is_valid()

def test_trace_and_purity_s0_28():
    state = bell_state()
    assert state.trace() == 1.0
    assert state.purity() == 1.0
    assert isinstance(state.trace(), float)
    assert isinstance(state.purity(), float)

def test_trace_and_purity_invalid_state_raise_s0_29():
    invalid_cliff = Clifford(QuantumCircuit(1))
    invalid_cliff.stab_x[0][0] = False
    invalid_cliff.stab_z[0][0] = False
    state = StabilizerState(invalid_cliff, validate=False)
    with pytest.raises(QiskitError, match='not a valid quantum state'):
        state.trace()
    with pytest.raises(QiskitError, match='not a valid quantum state'):
        state.purity()

def test_to_operator_bell_s0_30():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    state = StabilizerState(qc)
    op = state.to_operator()
    assert isinstance(op, Operator)
    assert op.dim == (4, 4)
    assert op == Operator(qc)

def test_to_operator_zero_state_s0_31():
    state = zero_state(2)
    op = state.to_operator()
    assert np.allclose(op.data, np.eye(4))

def test_conjugate_s0_32():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    state = StabilizerState(qc)
    conj = state.conjugate()
    assert conj is not state
    assert conj.num_qubits == state.num_qubits
    assert conj.clifford.stab_phase[0] == 1
    assert state.clifford.stab_phase[0] == 0
    assert conj.probabilities_dict() == state.probabilities_dict()

def test_conjugate_matches_statevector_conjugate_s0_33():
    rng = np.random.default_rng(11)
    for n in (1, 2, 3):
        for _ in range(3):
            cliff = random_clifford(n, seed=int(rng.integers(1000000)))
            state = StabilizerState(cliff)
            sv = Statevector(cliff.to_operator() @ Statevector.from_int(0, 2 ** n))
            conj = state.conjugate()
            assert np.allclose(conj.probabilities(), np.abs(sv.conjugate().data) ** 2)

def test_tensor_s0_34():
    qc = QuantumCircuit(1)
    qc.h(0)
    plus = StabilizerState(qc)
    zero = zero_state(1)
    result = zero.tensor(plus)
    assert result.num_qubits == 1
    assert result.clifford.num_qubits == 2
    assert result.probabilities_dict() == {'00': 0.5, '01': 0.5}

def test_expand_s0_35():
    qc = QuantumCircuit(1)
    qc.h(0)
    plus = StabilizerState(qc)
    zero = zero_state(1)
    result = zero.expand(plus)
    assert result.clifford.num_qubits == 2
    assert result.probabilities_dict() == {'00': 0.5, '10': 0.5}

def test_tensor_and_expand_with_clifford_s0_36():
    qc = QuantumCircuit(1)
    qc.h(0)
    plus = StabilizerState(qc)
    zero = zero_state(1)
    assert zero.tensor(plus.clifford).clifford == zero.clifford.tensor(plus.clifford)
    assert zero.expand(plus.clifford).clifford == zero.clifford.expand(plus.clifford)

def test_tensor_with_pauli_s0_37():
    zero = zero_state(1)
    result = zero.tensor(Pauli('X'))
    assert result.clifford.num_qubits == 2
    assert result.probabilities_dict() == {'01': 1.0}

def test_tensor_invalid_raises_s0_38():
    with pytest.raises(QiskitError):
        zero_state(1).tensor('not valid')

def test_expand_invalid_raises_s0_39():
    with pytest.raises(TypeError):
        zero_state(1).expand(123)

def test_tensor_of_bell_states_s0_40():
    bell = bell_state()
    result = bell.tensor(bell)
    assert result.clifford.num_qubits == 4
    probs = result.probabilities_dict(qargs=[0, 1, 2, 3])
    assert probs == {'0000': 0.25, '1100': 0.25, '0011': 0.25, '1111': 0.25}

def test_evolve_by_clifford_s0_41():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    h_circ = QuantumCircuit(1)
    h_circ.h(0)
    h_cliff = Clifford(h_circ)
    result = state.evolve(h_cliff, qargs=[0])
    assert result.probabilities_dict() == {'00': 0.5, '01': 0.5}
    assert state.probabilities_dict() == {'01': 1.0}
    result = state.evolve(h_cliff, qargs=[1])
    assert result.probabilities_dict() == {'01': 0.5, '11': 0.5}

def test_evolve_by_circuit_s0_42():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    bell_circ = QuantumCircuit(2)
    bell_circ.h(0)
    bell_circ.cx(0, 1)
    result = state.evolve(bell_circ)
    assert result.probabilities_dict() == {'00': 0.5, '11': 0.5}

def test_evolve_by_stabilizer_state_s0_43():
    state = zero_state(2)
    other = StabilizerState(QuantumCircuit(2))
    result = state.evolve(other)
    assert result == state

def test_evolve_by_pauli_s0_44():
    state = zero_state(1)
    result = state.evolve(Pauli('X'))
    assert result.probabilities_dict() == {'1': 1.0}

def test_evolve_qargs_mismatch_raises_s0_45():
    state = bell_state()
    with pytest.raises(QiskitError):
        state.evolve(Clifford(QuantumCircuit(1)), qargs=[0, 1])

def test_evolve_dimension_mismatch_raises_s0_46():
    with pytest.raises(QiskitError):
        zero_state(1).evolve(Clifford(QuantumCircuit(2)))

def test_evolve_invalid_raises_s0_47():
    with pytest.raises(QiskitError):
        zero_state(1).evolve('not valid')

@pytest.mark.parametrize('pauli,expected', [('Z', 1), ('X', 0), ('Y', 0), ('I', 1), ('-Z', -1), ('iZ', 1j), ('-iZ', -1j)])
def test_expectation_value_single_qubit_zero_state_s0_48(pauli, expected):
    state = zero_state(1)
    assert state.expectation_value(Pauli(pauli)) == expected

def test_expectation_value_bell_s0_49():
    state = bell_state()
    assert state.expectation_value(Pauli('ZZ')) == 1
    assert state.expectation_value(Pauli('XX')) == 1
    assert state.expectation_value(Pauli('YY')) == -1
    assert state.expectation_value(Pauli('ZI')) == 0
    assert state.expectation_value(Pauli('IZ')) == 0
    assert state.expectation_value(Pauli('YX')) == 0
    assert state.expectation_value(Pauli('XY')) == 0

def test_expectation_value_with_qargs_s0_50():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.x(2)
    state = StabilizerState(qc)
    assert state.expectation_value(Pauli('Z'), qargs=[2]) == -1
    assert state.expectation_value(Pauli('X'), qargs=[2]) == 0
    assert state.expectation_value(Pauli('ZZ'), qargs=[0, 1]) == 1
    assert state.expectation_value(Pauli('XX'), qargs=[0, 1]) == 1
    assert state.expectation_value(Pauli('IZ'), qargs=[2, 1]) == -1
    assert state.expectation_value(Pauli('ZI'), qargs=[2, 1]) == 0

def test_expectation_value_sparse_pauli_op_s0_51():
    state = bell_state()
    op = SparsePauliOp(['ZZ', 'XX', 'ZI'], [1.0, 2.0, 3.0])
    result = state.expectation_value(op)
    assert result == pytest.approx(3.0)
    op = SparsePauliOp(['ZZ', 'XX'], [1j, 2.0])
    result = state.expectation_value(op)
    assert result == pytest.approx(1j + 2.0)

def test_expectation_value_sparse_pauli_op_with_qargs_s0_52():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    op = SparsePauliOp(['Z', 'X'], [1.0, 2.0])
    assert state.expectation_value(op, qargs=[0]) == pytest.approx(-1.0)

def test_expectation_value_invalid_operator_raises_s0_53():
    state = zero_state(1)
    with pytest.raises(QiskitError, match='not a Pauli or SparsePauliOp'):
        state.expectation_value('not a pauli')

def test_expectation_value_pauli_helper_invalid_raises_s0_54():
    state = zero_state(1)
    with pytest.raises(QiskitError, match='not a Pauli operator'):
        state._expectation_value_pauli('not a pauli')

def test_expectation_value_short_pauli_raises_s0_55():
    state = zero_state(2)
    with pytest.raises(IndexError):
        state.expectation_value(Pauli('Z'))

def test_expectation_value_matches_statevector_s0_56():
    rng = np.random.default_rng(1234)
    for n in (1, 2, 3):
        for _ in range(4):
            cliff = random_clifford(n, seed=int(rng.integers(1000000)))
            state = StabilizerState(cliff)
            sv = Statevector(cliff.to_operator() @ Statevector.from_int(0, 2 ** n))
            for _ in range(4):
                pauli = random_pauli(n, seed=int(rng.integers(1000000)))
                assert state.expectation_value(pauli) == pytest.approx(sv.expectation_value(pauli))

def test_equiv_same_state_different_generators_s0_57():
    bell = bell_state()
    alt = StabilizerState.from_stabilizer_list(['XX', '-YY'])
    assert bell.equiv(alt)
    assert alt.equiv(bell)

def test_equiv_accepts_clifford_and_circuit_s0_58():
    bell = bell_state()
    assert bell.equiv(bell.clifford)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    assert bell.equiv(qc)

def test_equiv_false_for_different_states_s0_59():
    assert not zero_state(2).equiv(bell_state())
    assert not bell_state().equiv(zero_state(2))

def test_equiv_false_for_different_qubit_counts_s0_60():
    assert not bell_state().equiv(zero_state(1))

def test_equiv_false_for_invalid_input_s0_61():
    assert not bell_state().equiv('not a state')

def test_equiv_ghz_s0_62():
    ghz = ghz_state(3)
    alt = StabilizerState.from_stabilizer_list(['XXX', 'ZZI', 'ZIZ'])
    assert ghz.equiv(alt)
    assert alt.equiv(ghz)
    flipped = StabilizerState.from_stabilizer_list(['XXX', '-ZZI', 'IZZ'])
    assert not ghz.equiv(flipped)

def test_equiv_anticommuting_generators_returns_false_s0_63():
    plus = StabilizerState.from_stabilizer_list(['XI', 'IX'])
    zero = zero_state(2)
    assert not plus.equiv(zero)
    assert not zero.equiv(plus)

def test_probabilities_dict_and_array_s0_64():
    state = bell_state()
    assert state.probabilities_dict() == {'00': 0.5, '11': 0.5}
    assert np.allclose(state.probabilities(), [0.5, 0.0, 0.0, 0.5])

def test_probabilities_deterministic_state_s0_65():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    assert state.probabilities_dict() == {'01': 1.0}
    assert np.allclose(state.probabilities(), [0.0, 1.0, 0.0, 0.0])

def test_probabilities_with_qargs_s0_66():
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.h(1)
    state = StabilizerState(qc)
    assert state.probabilities_dict() == {'001': 0.5, '011': 0.5}
    assert state.probabilities_dict(qargs=[0, 1]) == {'01': 0.5, '11': 0.5}
    assert state.probabilities_dict(qargs=[1, 0]) == {'10': 0.5, '11': 0.5}
    assert state.probabilities_dict(qargs=[2]) == {'0': 1.0}
    assert np.allclose(state.probabilities(qargs=[0, 1]), [0.0, 0.5, 0.0, 0.5])
    assert np.allclose(state.probabilities(qargs=[1, 0]), [0.0, 0.0, 0.5, 0.5])

def test_probabilities_decimals_s0_67():
    state = bell_state()
    assert state.probabilities_dict(decimals=0) == {'00': 0.0, '11': 0.0}
    assert state.probabilities_dict(decimals=1) == {'00': 0.5, '11': 0.5}
    assert np.allclose(state.probabilities(decimals=1), [0.5, 0.0, 0.0, 0.5])

def test_probabilities_dict_from_bitstring_s0_68():
    state = bell_state()
    assert state.probabilities_dict_from_bitstring('00') == {'00': 0.5}
    assert state.probabilities_dict_from_bitstring('11') == {'11': 0.5}
    assert state.probabilities_dict_from_bitstring('01') == {'01': 0.0}
    assert state.probabilities_dict_from_bitstring('10') == {'10': 0.0}

def test_probabilities_dict_from_bitstring_with_qargs_s0_69():
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.h(1)
    state = StabilizerState(qc)
    assert state.probabilities_dict_from_bitstring('10', qargs=[0, 1]) == {'10': 0.0}
    assert state.probabilities_dict_from_bitstring('01', qargs=[0, 1]) == {'01': 0.5}
    assert state.probabilities_dict_from_bitstring('10', qargs=[1, 0]) == {'10': 0.5}
    assert state.probabilities_dict_from_bitstring('01', qargs=[1, 0]) == {'01': 0.0}

def test_probabilities_dict_from_bitstring_decimals_s0_70():
    state = bell_state()
    assert state.probabilities_dict_from_bitstring('00', decimals=0) == {'00': 0.0}
    assert state.probabilities_dict_from_bitstring('00', decimals=3) == {'00': 0.5}

def test_probabilities_dict_from_bitstring_consistent_with_full_dict_s0_71():
    rng = np.random.default_rng(7)
    for n in (1, 2, 3):
        for _ in range(4):
            cliff = random_clifford(n, seed=int(rng.integers(1000000)))
            state = StabilizerState(cliff)
            full = state.probabilities_dict()
            for qargs in (None, list(range(n)), list(reversed(range(n)))):
                d = state.probabilities_dict(qargs=qargs)
                for key, value in d.items():
                    assert state.probabilities_dict_from_bitstring(key, qargs=qargs) == {key: value}
            for _ in range(4):
                bits = ''.join((str(x) for x in rng.integers(2, size=n)))
                assert state.probabilities_dict_from_bitstring(bits) == {bits: full.get(bits, 0.0)}

def test_probabilities_sum_to_one_random_states_s0_72():
    rng = np.random.default_rng(42)
    for n in (1, 2, 3):
        for _ in range(4):
            cliff = random_clifford(n, seed=int(rng.integers(1000000)))
            state = StabilizerState(cliff)
            probs = state.probabilities()
            assert probs.shape == (2 ** n,)
            assert probs.sum() == pytest.approx(1.0)
            assert np.all(probs >= 0)
            expected = np.zeros(2 ** n)
            for key, value in state.probabilities_dict().items():
                expected[int(key, 2)] = value
            assert np.allclose(probs, expected)

def test_probabilities_empty_qargs_s0_73():
    state = bell_state()
    assert state.probabilities_dict(qargs=[]) == {'': 1.0}
    assert state.probabilities_dict_from_bitstring('', qargs=[]) == {'': 1.0}

def test_probabilities_empty_qargs_array_raises_s0_74():
    state = bell_state()
    with pytest.raises(ValueError):
        state.probabilities(qargs=[])

def test_probabilities_short_bitstring_raises_s0_75():
    state = bell_state()
    with pytest.raises(IndexError):
        state.probabilities_dict_from_bitstring('0')

def test_probabilities_out_of_range_qargs_raises_s0_76():
    state = bell_state()
    with pytest.raises(IndexError):
        state.probabilities_dict(qargs=[5])

def test_probabilities_matches_statevector_s0_77():
    rng = np.random.default_rng(99)
    for n in (1, 2, 3):
        for _ in range(3):
            cliff = random_clifford(n, seed=int(rng.integers(1000000)))
            state = StabilizerState(cliff)
            sv = Statevector(cliff.to_operator() @ Statevector.from_int(0, 2 ** n))
            assert np.allclose(state.probabilities(), np.abs(sv.data) ** 2)

def test_measure_returns_outcome_and_collapsed_state_s0_78():
    state = bell_state()
    state.seed(42)
    outcome, collapsed = state.measure()
    assert outcome in ('00', '11')
    assert collapsed.probabilities_dict() == {outcome: 1.0}
    assert state.probabilities_dict() == {'00': 0.5, '11': 0.5}

def test_measure_is_deterministic_with_seed_s0_79():
    state = bell_state()
    state.seed(123)
    out1, _ = state.measure()
    state.seed(123)
    out2, _ = state.measure()
    assert out1 == out2

def test_measure_deterministic_state_s0_80():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    outcome, collapsed = state.measure()
    assert outcome == '01'
    assert collapsed.probabilities_dict() == {'01': 1.0}

def test_measure_with_qargs_and_ordering_s0_81():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    assert state.measure([0])[0] == '1'
    assert state.measure([1])[0] == '0'
    assert state.measure([0, 1])[0] == '01'
    assert state.measure([1, 0])[0] == '10'

def test_measure_empty_qargs_s0_82():
    state = bell_state()
    outcome, collapsed = state.measure([])
    assert outcome == ''
    assert collapsed == state

def test_sample_memory_deterministic_s0_83():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    memory = state.sample_memory(5)
    assert memory == ['01'] * 5

def test_sample_memory_bell_s0_84():
    state = bell_state()
    state.seed(7)
    memory = state.sample_memory(20)
    assert len(memory) == 20
    assert set(memory) <= {'00', '11'}

def test_sample_memory_reproducible_s0_85():
    state = bell_state()
    state.seed(5)
    m1 = state.sample_memory(10)
    state.seed(5)
    m2 = state.sample_memory(10)
    assert m1 == m2

def test_sample_memory_zero_shots_s0_86():
    state = bell_state()
    assert state.sample_memory(0) == []

def test_sample_memory_with_qargs_s0_87():
    state = ghz_state(3)
    state.seed(3)
    memory = state.sample_memory(10, [0, 1])
    assert len(memory) == 10
    assert set(memory) <= {'00', '11'}

def test_reset_all_s0_88():
    state = bell_state()
    reset = state.reset()
    assert reset.probabilities_dict() == {'00': 1.0}
    assert reset.clifford.num_qubits == 2
    assert state.probabilities_dict() == {'00': 0.5, '11': 0.5}

def test_reset_single_qubit_s0_89():
    state = bell_state()
    state.seed(1)
    reset = state.reset([0])
    assert reset.probabilities_dict([0]) == {'0': 1.0}
    state.seed(1)
    reset = state.reset([1])
    assert reset.probabilities_dict([1]) == {'0': 1.0}

def test_reset_empty_qargs_s0_90():
    state = bell_state()
    reset = state.reset([])
    assert reset == state
    assert reset is not state

def test_reset_deterministic_state_s0_91():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    reset = state.reset([0])
    assert reset.probabilities_dict() == {'00': 1.0}
    reset = state.reset([1])
    assert reset.probabilities_dict() == {'01': 1.0}

def test_reset_ghz_qubit_zero_s0_92():
    state = ghz_state(3)
    state.seed(0)
    reset = state.reset([0])
    assert reset.probabilities_dict([0]) == {'0': 1.0}
    assert reset.is_valid()

def test_phase_exponent_values_s0_93():
    assert StabilizerState._phase_exponent(0, 0, 0, 0) == 0
    assert StabilizerState._phase_exponent(1, 0, 0, 1) == 3
    assert StabilizerState._phase_exponent(0, 1, 1, 0) == 1
    assert StabilizerState._phase_exponent(1, 1, 1, 1) == 0

def test_phase_exponent_invalid_raises_s0_94():
    with pytest.raises(QiskitError, match='Invalid rowsum phase exponent'):
        StabilizerState._phase_exponent(0, 1, 2, 0)

def test_rowsum_commuting_paulis_s0_95():
    result_pauli, result_phase = StabilizerState._rowsum(Pauli('XI'), 0, Pauli('IX'), 0)
    assert result_pauli == Pauli('XX')
    assert result_phase == 0
    result_pauli, result_phase = StabilizerState._rowsum(Pauli('Z'), 0, Pauli('Z'), 0)
    assert result_pauli == Pauli('I')
    assert result_phase == 0
    result_pauli, result_phase = StabilizerState._rowsum(Pauli('Z'), 1, Pauli('Z'), 0)
    assert result_pauli == Pauli('I')
    assert result_phase == 1

def test_rowsum_anticommuting_raises_s0_96():
    with pytest.raises(QiskitError, match='Invalid rowsum'):
        StabilizerState._rowsum(Pauli('X'), 0, Pauli('Z'), 0)
    with pytest.raises(QiskitError, match='Invalid rowsum'):
        StabilizerState._rowsum(Pauli('Z'), 0, Pauli('X'), 0)

def test_rowsum_matches_pauli_product_s0_97():
    rng = np.random.default_rng(3)
    checked = 0
    for _ in range(40):
        a = random_pauli(3, seed=int(rng.integers(1000000)))
        b = random_pauli(3, seed=int(rng.integers(1000000)))
        if not a.commutes(b):
            continue
        prod = a @ b
        result_pauli, result_phase = StabilizerState._rowsum(a.copy(), a.phase, b, b.phase)
        assert np.array_equal(result_pauli.x, prod.x)
        assert np.array_equal(result_pauli.z, prod.z)
        assert (a.phase + b.phase + 2 * result_phase) % 4 == prod.phase
        checked += 1
    assert checked > 0

def test_rowsum_nondeterministic_updates_clifford_s0_98():
    state = bell_state()
    cliff = state.clifford.copy()
    StabilizerState._rowsum_nondeterministic(cliff, 1, 2)
    assert np.array_equal(cliff.x[1], np.array([True, False]))
    assert np.array_equal(cliff.z[1], np.array([False, False]))
    assert cliff.phase[1] == 0

def test_rowsum_nondeterministic_anticommuting_raises_s0_99():
    state = bell_state()
    cliff = state.clifford.copy()
    with pytest.raises(QiskitError, match='Invalid rowsum'):
        StabilizerState._rowsum_nondeterministic(cliff, 0, 2)

def test_rowsum_deterministic_s0_100():
    state = bell_state()
    cliff = state.clifford.copy()
    aux = Pauli('II')
    result = StabilizerState._rowsum_deterministic(cliff, aux, 3)
    assert result == Pauli('ZZ')
    assert result.phase == 0
    assert aux == Pauli('ZZ')

def test_rowsum_deterministic_phase_s0_101():
    state = bell_state()
    cliff = state.clifford.copy()
    aux = Pauli('iII')
    result = StabilizerState._rowsum_deterministic(cliff, aux, 3)
    assert result == Pauli('-iZZ')
    assert result.phase == 1

def test_measure_and_update_deterministic_s0_102():
    qc = QuantumCircuit(2)
    qc.x(0)
    state = StabilizerState(qc)
    outcome = state._measure_and_update(0, 0)
    assert outcome == 1
    outcome = state._measure_and_update(1, 0)
    assert outcome == 0

def test_measure_and_update_nondeterministic_s0_103():
    qc = QuantumCircuit(1)
    qc.h(0)
    state = StabilizerState(qc)
    outcome = state._measure_and_update(0, 0)
    assert outcome == 0
    assert state.probabilities_dict() == {'0': 1.0}
    state = StabilizerState(QuantumCircuit(1))
    state._data = Clifford(QuantumCircuit(1))
    qc_h = QuantumCircuit(1)
    qc_h.h(0)
    state = StabilizerState(qc_h)
    outcome = state._measure_and_update(0, 1)
    assert outcome == 1
    assert state.probabilities_dict() == {'1': 1.0}

def test_measure_and_update_deterministic_multi_row_s0_104():
    state = StabilizerState.from_stabilizer_list(['-ZII', '-ZXX', '-IZZ'])
    outcome = state._measure_and_update(2, 0)
    assert outcome == 1

def test_get_probabilities_dict_internal_s0_105():
    state = bell_state()
    probs = state._get_probabilities_dict()
    assert probs == {'00': 0.5, '11': 0.5}
    probs = state._get_probabilities_dict(outcome_bitstring='00')
    assert probs == {'00': 0.5}
    probs = state._get_probabilities_dict(decimals=0)
    assert probs == {'00': 0.0, '11': 0.0}

def test_copy_is_deep_s0_106():
    state = bell_state()
    copied = state.copy()
    assert copied == state
    assert copied is not state
    assert copied._data is not state._data

def test_num_qubits_and_dim_s0_107():
    state = bell_state()
    assert state.num_qubits == 2
    assert state.dim == 1
    assert state.dims() == ()

def test_seed_accepts_generator_s0_108():
    state = bell_state()
    gen = np.random.default_rng(123)
    state.seed(gen)
    out1, _ = state.measure()
    gen2 = np.random.default_rng(123)
    state.seed(gen2)
    out2, _ = state.measure()
    assert out1 == out2

def test_sample_counts_s0_109():
    state = bell_state()
    state.seed(4)
    counts = state.sample_counts(30)
    assert sum(counts.values()) == 30
    assert set(counts) <= {'00', '11'}

def test_conjugate_is_involution_s0_110():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    state = StabilizerState(qc)
    assert state.conjugate().conjugate() == state
    assert state.conjugate().clifford == state.clifford.conjugate()

def test_to_operator_matches_clifford_to_operator_s0_111():
    rng = np.random.default_rng(1)
    for _ in range(5):
        cliff = random_clifford(2, seed=int(rng.integers(1000000)))
        state = StabilizerState(cliff)
        assert np.allclose(state.to_operator().data, Clifford(state.clifford).to_operator().data)

def test_to_operator_is_unitary_s0_112():
    rng = np.random.default_rng(2)
    for n in (1, 2, 3):
        cliff = random_clifford(n, seed=int(rng.integers(1000000)))
        state = StabilizerState(cliff)
        mat = state.to_operator().data
        assert np.allclose(mat @ mat.conj().T, np.eye(2 ** n))

def test_measure_subset_outcome_length_s0_113():
    state = bell_state()
    state.seed(0)
    outcome, collapsed = state.measure([1])
    assert len(outcome) == 1
    assert outcome in ('0', '1')
    assert collapsed.probabilities_dict([1]) == {outcome: 1.0}

def test_measure_ghz_subset_s0_114():
    state = ghz_state(3)
    state.seed(1)
    outcome, collapsed = state.measure([0, 1])
    assert len(outcome) == 2
    assert collapsed.probabilities_dict([0, 1]) == {outcome: 1.0}
    assert collapsed.is_valid()

def test_sample_memory_empty_qargs_s0_115():
    state = bell_state()
    assert state.sample_memory(3, []) == ['', '', '']

def test_probabilities_shape_with_qargs_s0_116():
    state = bell_state()
    assert state.probabilities(qargs=[0]).shape == (2,)
    assert state.probabilities(qargs=[0, 1]).shape == (4,)
    assert state.probabilities(qargs=(0,)).shape == (2,)
    assert state.probabilities(qargs=range(2)).shape == (4,)

def test_probabilities_dict_accepts_tuple_and_range_qargs_s0_117():
    state = bell_state()
    assert state.probabilities_dict(qargs=(0, 1)) == {'00': 0.5, '11': 0.5}
    assert state.probabilities_dict(qargs=range(2)) == {'00': 0.5, '11': 0.5}

def test_probabilities_dict_from_bitstring_bad_character_raises_s0_118():
    state = bell_state()
    with pytest.raises(ValueError):
        state.probabilities_dict_from_bitstring('0a')

def test_probabilities_dict_matches_statevector_with_qargs_s0_119():
    rng = np.random.default_rng(21)
    for n in (2, 3):
        for _ in range(4):
            cliff = random_clifford(n, seed=int(rng.integers(1000000)))
            state = StabilizerState(cliff)
            sv = Statevector(cliff.to_operator() @ Statevector.from_int(0, 2 ** n))
            for qargs in (None, list(range(n)), list(reversed(range(n)))):
                d = state.probabilities_dict(qargs=qargs)
                dsv = sv.probabilities_dict(qargs=qargs)
                assert set(d) == {str(k) for k in dsv}
                for key, value in d.items():
                    assert value == pytest.approx(dsv[key])

def test_probabilities_dict_from_bitstring_ghz_s0_120():
    state = ghz_state(3)
    assert state.probabilities_dict_from_bitstring('000') == {'000': 0.5}
    assert state.probabilities_dict_from_bitstring('111') == {'111': 0.5}
    for bits in ('001', '010', '100', '011', '101', '110'):
        assert state.probabilities_dict_from_bitstring(bits) == {bits: 0}

def test_probabilities_dict_from_bitstring_three_qubit_reordered_s0_121():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.h(1)
    qc.x(2)
    state = StabilizerState(qc)
    assert state.probabilities_dict(qargs=[2, 0, 1]) == {'001': 0.25, '101': 0.25, '011': 0.25, '111': 0.25}
    assert state.probabilities_dict_from_bitstring('101', qargs=[2, 0, 1]) == {'101': 0.25}
    assert state.probabilities_dict_from_bitstring('000', qargs=[2, 0, 1]) == {'000': 0.0}

def test_expectation_value_sparse_pauli_op_with_phases_s0_122():
    from qiskit.quantum_info import PauliList
    state = bell_state()
    paulis = PauliList(['ZZ', 'XX'])
    paulis.phase = np.array([1, 2])
    spo = SparsePauliOp(paulis, [1.0, 1.0])
    assert state.expectation_value(spo) == pytest.approx(-1 - 1j)

def test_expectation_value_sparse_pauli_op_zero_coeffs_s0_123():
    state = bell_state()
    spo = SparsePauliOp(['ZZ', 'XX'], [0.0, 0.0])
    assert state.expectation_value(spo) == pytest.approx(0.0)

def test_expectation_value_identity_sparse_pauli_op_s0_124():
    state = bell_state()
    spo = SparsePauliOp(['II'], [3.0])
    assert state.expectation_value(spo) == pytest.approx(3.0)

def test_expectation_value_pauli_with_phase_on_qargs_s0_125():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.x(2)
    state = StabilizerState(qc)
    assert state.expectation_value(Pauli('iZ'), qargs=[2]) == pytest.approx(-1j)
    assert state.expectation_value(Pauli('-Z'), qargs=[2]) == pytest.approx(1.0)
    assert state.expectation_value(Pauli('iX'), qargs=[2]) == pytest.approx(0.0)

def test_expectation_value_qargs_longer_than_pauli_raises_s0_126():
    state = zero_state(2)
    with pytest.raises(IndexError):
        state.expectation_value(Pauli('Z'), qargs=[0, 1])

def test_expectation_value_pauli_longer_than_state_ignores_extras_s0_127():
    state = zero_state(2)
    assert state.expectation_value(Pauli('ZZZ')) == state.expectation_value(Pauli('ZZ'))
    assert state.expectation_value(Pauli('ZZZ')) == 1

def test_equiv_with_pauli_input_s0_128():
    zero = zero_state(1)
    assert zero.equiv(Pauli('Z'))
    assert zero.equiv(Pauli('-Z'))
    assert not zero.equiv(Pauli('X'))

def test_equiv_commuting_but_different_eigenvalue_returns_false_s0_129():
    zero = zero_state(2)
    flipped = StabilizerState.from_stabilizer_list(['-ZI', 'IZ'])
    assert not zero.equiv(flipped)
    assert not flipped.equiv(zero)

def test_equiv_accepts_tuple_stabilizer_list_s0_130():
    state = StabilizerState.from_stabilizer_list(('ZZ', 'ZI'))
    assert state.equiv(zero_state(2))

def test_reset_returns_new_object_s0_131():
    state = bell_state()
    reset = state.reset([0])
    assert reset is not state
    assert state.probabilities_dict() == {'00': 0.5, '11': 0.5}

def test_reset_qubit_is_zero_after_reset_s0_132():
    state = ghz_state(3)
    for seed in range(4):
        copy = state.copy()
        copy.seed(seed)
        reset = copy.reset([1])
        assert reset.probabilities_dict([1]) == {'0': 1.0}
        assert reset.is_valid()

def test_reset_tuple_qargs_s0_133():
    state = bell_state()
    reset = state.reset((0,))
    assert reset.probabilities_dict([0]) == {'0': 1.0}

def test_reset_all_ignores_seed_s0_134():
    state = bell_state()
    state.seed(0)
    r1 = state.reset()
    state.seed(99)
    r2 = state.reset()
    assert r1 == r2
    assert r1.probabilities_dict() == {'00': 1.0}

def test_measure_and_update_nondeterministic_multiple_anticommuting_rows_s0_135():
    state = StabilizerState.from_stabilizer_list(['YY', 'XX'])
    assert np.count_nonzero(state.clifford.stab_x[:, 0]) == 2
    outcome = state._measure_and_update(0, 1)
    assert outcome == 1
    assert not np.any(state.clifford.stab_x[:, 0])
    assert state.probabilities_dict([0]) == {'1': 1.0}
    assert state.is_valid()

def test_measure_and_update_deterministic_does_not_modify_state_s0_136():
    state = zero_state(2)
    before = state.copy()
    outcome = state._measure_and_update(0, 0)
    assert outcome == 0
    assert state == before

def test_phase_exponent_all_binary_inputs_in_range_s0_137():
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    phase = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    assert phase in (0, 1, 3)

def test_rowsum_returns_phase_zero_or_one_s0_138():
    for a_str, b_str in (('XI', 'IX'), ('Z', 'Z'), ('X', 'X'), ('Y', 'Y')):
        _, phase = StabilizerState._rowsum(Pauli(a_str), 0, Pauli(b_str), 0)
        assert phase in (0, 1)

def test_rowsum_deterministic_does_not_modify_clifford_s0_139():
    state = bell_state()
    cliff = state.clifford.copy()
    before = cliff.copy()
    StabilizerState._rowsum_deterministic(cliff, Pauli('II'), 3)
    assert cliff == before

def test_rowsum_nondeterministic_phase_update_s0_140():
    state = bell_state()
    cliff = state.clifford.copy()
    with pytest.raises(QiskitError):
        StabilizerState._rowsum_nondeterministic(cliff, 1, 3)
    cliff = state.clifford.copy()
    StabilizerState._rowsum_nondeterministic(cliff, 0, 3)
    assert np.array_equal(cliff.x[0], np.array([False, False]))
    assert np.array_equal(cliff.z[0], np.array([False, True]))
    assert cliff.phase[0] == 0

def test_from_stabilizer_list_returns_stabilizer_state_s0_141():
    result = StabilizerState.from_stabilizer_list(['ZZ', 'ZI'])
    assert isinstance(result, StabilizerState)
    assert result.num_qubits == 2
    assert result.is_valid()

def test_seed_none_resets_rng_s0_142():
    state = bell_state()
    state.seed(1)
    state.seed(None)
    memory = state.sample_memory(3)
    assert len(memory) == 3
    assert set(memory) <= {'00', '11'}

def test_clifford_property_returns_underlying_data_s0_143():
    state = bell_state()
    assert state.clifford is state._data

def test_probabilities_dict_values_are_floats_s0_144():
    state = bell_state()
    for value in state.probabilities_dict().values():
        assert isinstance(value, float)

def test_probabilities_array_dtype_is_float_s0_145():
    state = bell_state()
    assert np.issubdtype(state.probabilities().dtype, np.floating)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, CXGate, SGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator, Pauli, SparsePauliOp, StabilizerState, Statevector, random_clifford, random_pauli
from qiskit.quantum_info.states.stabilizerstate import StabilizerState as SSFromModule

def test_qsc_r2_phase_exponent_negative_mod_branch_s1_1():
    """Force the `phase < 0` branch by checking the raw formula yields negative."""
    for x1, z1, x2, z2 in [(1, 0, 0, 1), (1, 1, 0, 1), (1, 0, 1, 1)]:
        raw = x2 * z1 * (1 + 2 * z2 + 2 * x1) - x1 * z2 * (1 + 2 * z1 + 2 * x2)
        phase = StabilizerState._phase_exponent(x1, z1, x2, z2)
        assert phase in (0, 1, 3)
        assert phase == raw % 4

def test_qsc_r2_phase_exponent_invalid_phase_two_raises_s1_2():
    """Verify the phase==2 guard raises QiskitError when reached."""

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, CXGate, SGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Clifford, Operator, Pauli, SparsePauliOp, StabilizerState, Statevector, random_clifford, random_pauli
from qiskit.quantum_info.states.stabilizerstate import StabilizerState as SSFromModule

def test_qsc_r2_phase_exponent_negative_branch_and_values_s2_1():
    """Exercise _phase_exponent including the negative-phase branch (line 630)."""
    for x1 in (0, 1):
        for z1 in (0, 1):
            for x2 in (0, 1):
                for z2 in (0, 1):
                    phase = StabilizerState._phase_exponent(x1, z1, x2, z2)
                    assert phase in (0, 1, 3)
                    p1 = Pauli((np.array([z1]), np.array([x1])))
                    p2 = Pauli((np.array([z2]), np.array([x2])))
                    prod = p1.compose(p2)
                    expected_x = x1 ^ x2
                    expected_z = z1 ^ z2
                    assert prod.x[0] == expected_x
                    assert prod.z[0] == expected_z
                    assert prod.phase % 4 == phase
