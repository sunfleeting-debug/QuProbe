# === Segment 0 ===
import pytest
from math import pi
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZGate, XGate
from qiskit.quantum_info import Statevector, Operator
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator, synth_phase_oracle_from_esop, synth_bit_oracle_from_esop

class _FakeTruthTable:
    """Minimal truth-table stand-in supporting indexing and num_bits."""

    def __init__(self, num_bits, values):
        self.num_bits = num_bits
        self._values = values

    def __getitem__(self, assignment):
        return self._values[tuple(assignment)]

def _make_truth_table(num_bits, func):
    values = {}
    for bits in range(2 ** num_bits):
        assignment = tuple((bool(bits >> num_bits - 1 - i & 1) for i in range(num_bits)))
        values[assignment] = bool(func(*assignment))
    return _FakeTruthTable(num_bits, values)

def test_esop_generator_constant_false_s0_1_s0_1_s0_1():
    tt = _make_truth_table(2, lambda a, b: False)
    gen = EsopGenerator(tt)
    assert gen.esop == []

def test_esop_generator_constant_true_s0_2_s0_2_s0_2():
    tt = _make_truth_table(2, lambda a, b: True)
    gen = EsopGenerator(tt)
    assert gen.esop == ['--']

def test_esop_generator_single_variable_s0_3_s0_3_s0_3():
    tt = _make_truth_table(1, lambda a: a)
    gen = EsopGenerator(tt)
    assert gen.esop == ['1']

def test_esop_generator_single_variable_negated_s0_4_s0_4_s0_4():
    tt = _make_truth_table(1, lambda a: not a)
    gen = EsopGenerator(tt)
    assert gen.esop == ['0']

def test_esop_generator_and_function_s0_5_s0_5_s0_5():
    tt = _make_truth_table(2, lambda a, b: a and b)
    gen = EsopGenerator(tt)
    assert gen.esop == ['11']

def test_esop_generator_xor_function_s0_6_s0_6_s0_6():
    tt = _make_truth_table(2, lambda a, b: a ^ b)
    gen = EsopGenerator(tt)
    assert sorted(gen.esop) == sorted(['01', '10'])

def test_esop_generator_or_function_s0_7_s0_7_s0_7():
    tt = _make_truth_table(2, lambda a, b: a or b)
    gen = EsopGenerator(tt)
    assert sorted(gen.esop) == sorted(['01', '1-'])

def test_esop_generator_populates_cofactor_table_s0_8_s0_8_s0_8():
    tt = _make_truth_table(2, lambda a, b: a and b)
    gen = EsopGenerator(tt)
    assert () in gen.cofactor_table
    assert (False,) in gen.cofactor_table
    assert (True,) in gen.cofactor_table

def test_esop_generator_clause_diff_s0_9_s0_9_s0_9():
    tt = _make_truth_table(2, lambda a, b: a and b)
    gen = EsopGenerator(tt)
    assert gen.clause_diff('01', '11') == [0]
    assert gen.clause_diff('01', '10') == [0, 1]
    assert gen.clause_diff('11', '11') == []

def test_esop_generator_combine_and_optimize_s0_10_s0_10_s0_10():
    tt = _make_truth_table(2, lambda a, b: a and b)
    gen = EsopGenerator(tt)
    combined = gen.combine_and_optimize(['01'], ['11'])
    assert combined == ['-1']

def test_esop_generator_combine_and_optimize_no_merge_s0_11_s0_11_s0_11():
    tt = _make_truth_table(2, lambda a, b: a and b)
    gen = EsopGenerator(tt)
    combined = gen.combine_and_optimize(['00'], ['11'])
    assert sorted(combined) == sorted(['00', '11'])

def test_phase_oracle_empty_esop_s0_12_s0_12_s0_12():
    qc = synth_phase_oracle_from_esop([], 2)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    assert len(qc.data) == 0

def test_phase_oracle_dont_care_clause_adds_global_phase_s0_13_s0_13_s0_13():
    qc = synth_phase_oracle_from_esop(['--'], 2)
    assert qc.num_qubits == 2
    assert qc.global_phase == pytest.approx(pi)
    assert len(qc.data) == 0

def test_phase_oracle_single_qubit_positive_s0_14_s0_14_s0_14():
    qc = synth_phase_oracle_from_esop(['1'], 1)
    assert qc.num_qubits == 1
    assert len(qc.data) == 1
    assert qc.data[0].operation.name == 'z'

def test_phase_oracle_single_qubit_negative_s0_15_s0_15_s0_15():
    qc = synth_phase_oracle_from_esop(['0'], 1)
    assert qc.num_qubits == 1
    names = [inst.operation.name for inst in qc.data]
    assert names == ['x', 'z', 'x']

def test_phase_oracle_two_qubit_clause_s0_16_s0_16_s0_16():
    qc = synth_phase_oracle_from_esop(['11'], 2)
    assert qc.num_qubits == 2
    assert len(qc.data) == 1
    op = qc.data[0].operation
    assert op.name == 'cz'

def test_phase_oracle_two_qubit_clause_with_zero_control_s0_17_s0_17_s0_17():
    qc = synth_phase_oracle_from_esop(['01'], 2)
    assert qc.num_qubits == 2
    assert len(qc.data) == 1
    op = qc.data[0].operation
    assert op.name == 'cz_o0'

def test_phase_oracle_three_qubit_clause_s0_18_s0_18_s0_18():
    qc = synth_phase_oracle_from_esop(['111'], 3)
    assert qc.num_qubits == 3
    assert len(qc.data) == 1
    op = qc.data[0].operation
    assert op.name == 'ccz'

def test_phase_oracle_multiple_clauses_s0_19_s0_19_s0_19():
    qc = synth_phase_oracle_from_esop(['01', '10'], 2)
    assert qc.num_qubits == 2
    assert len(qc.data) > 0

def test_phase_oracle_global_phase_accumulates_s0_20_s0_20_s0_20():
    qc = synth_phase_oracle_from_esop(['--', '--'], 2)
    assert qc.global_phase == pytest.approx(0.0)

def test_bit_oracle_empty_esop_s0_21_s0_21_s0_21():
    qc = synth_bit_oracle_from_esop([], 2)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    assert len(qc.data) == 0

def test_bit_oracle_dont_care_clause_flips_output_s0_22_s0_22_s0_22():
    qc = synth_bit_oracle_from_esop(['--'], 2)
    assert qc.num_qubits == 2
    assert len(qc.data) == 1
    assert qc.data[0].operation.name == 'x'
    assert qc.data[0].qubits[0]._index == 1

def test_bit_oracle_single_qubit_clause_s0_23_s0_23_s0_23():
    qc = synth_bit_oracle_from_esop(['1'], 2)
    assert qc.num_qubits == 2
    assert len(qc.data) == 1
    op = qc.data[0].operation
    assert op.name == 'cx'

def test_bit_oracle_two_qubit_clause_s0_24_s0_24_s0_24():
    qc = synth_bit_oracle_from_esop(['11'], 3)
    assert qc.num_qubits == 3
    assert len(qc.data) == 1
    op = qc.data[0].operation
    assert op.name == 'ccx'

def test_bit_oracle_two_qubit_clause_with_zero_control_s0_25_s0_25_s0_25():
    qc = synth_bit_oracle_from_esop(['01'], 3)
    assert qc.num_qubits == 3
    assert len(qc.data) == 1
    op = qc.data[0].operation
    assert 'x' in op.name

def test_bit_oracle_multiple_clauses_s0_26_s0_26_s0_26():
    qc = synth_bit_oracle_from_esop(['01', '10'], 3)
    assert qc.num_qubits == 3
    assert len(qc.data) == 2

def test_bit_oracle_output_qubit_is_last_s0_27_s0_27_s0_27():
    qc = synth_bit_oracle_from_esop(['11'], 3)
    assert qc.num_qubits == 3
    qubit_indices = [q._index for q in qc.data[0].qubits]
    assert qubit_indices[-1] == 2

def test_end_to_end_and_function_phase_oracle_s0_28_s0_28_s0_28():
    tt = _make_truth_table(2, lambda a, b: a and b)
    gen = EsopGenerator(tt)
    qc = synth_phase_oracle_from_esop(gen.esop, 2)
    assert qc.num_qubits == 2
    assert len(qc.data) == 1

def test_end_to_end_and_function_bit_oracle_s0_29_s0_29_s0_29():
    tt = _make_truth_table(2, lambda a, b: a and b)
    gen = EsopGenerator(tt)
    qc = synth_bit_oracle_from_esop(gen.esop, 3)
    assert qc.num_qubits == 3
    assert len(qc.data) == 1

def test_end_to_end_xor_function_bit_oracle_s0_30_s0_30_s0_30():
    tt = _make_truth_table(2, lambda a, b: a ^ b)
    gen = EsopGenerator(tt)
    qc = synth_bit_oracle_from_esop(gen.esop, 3)
    assert qc.num_qubits == 3
    assert len(qc.data) == 2
import pytest
from math import pi
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZGate, XGate
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator, synth_phase_oracle_from_esop, synth_bit_oracle_from_esop

class _FakeTruthTable_s1:
    """Minimal truth-table stand-in supporting indexing and num_bits."""

    def __init__(self, num_bits, values):
        self.num_bits = num_bits
        self._values = values

    def __getitem__(self, assignment):
        return self._values[assignment]

def test_esop_generator_constant_false_truth_table_s1_1_s0_31_s0_31():
    tt = _FakeTruthTable_s1(2, {(False, False): False, (False, True): False, (True, False): False, (True, True): False})
    gen = EsopGenerator(tt)
    assert gen.esop == []

def test_esop_generator_constant_true_truth_table_s1_2_s0_32_s0_32():
    tt = _FakeTruthTable_s1(2, {(False, False): True, (False, True): True, (True, False): True, (True, True): True})
    gen = EsopGenerator(tt)
    assert gen.esop == ['--']

def test_esop_generator_single_variable_identity_s1_3_s0_33_s0_33():
    tt = _FakeTruthTable_s1(1, {(False,): False, (True,): True})
    gen = EsopGenerator(tt)
    assert gen.esop == ['1']

def test_esop_generator_single_variable_negation_s1_4_s0_34_s0_34():
    tt = _FakeTruthTable_s1(1, {(False,): True, (True,): False})
    gen = EsopGenerator(tt)
    assert gen.esop == ['0']

def test_esop_generator_xor_function_s1_5_s0_35_s0_35():
    tt = _FakeTruthTable_s1(2, {(False, False): False, (False, True): True, (True, False): True, (True, True): False})
    gen = EsopGenerator(tt)
    assert len(gen.esop) == 2
    assert set(gen.esop) == {'01', '10'}

def test_esop_generator_and_function_s1_6_s0_36_s0_36():
    tt = _FakeTruthTable_s1(2, {(False, False): False, (False, True): False, (True, False): False, (True, True): True})
    gen = EsopGenerator(tt)
    assert gen.esop == ['11']

def test_esop_generator_cofactor_table_populated_s1_7_s0_37_s0_37():
    tt = _FakeTruthTable_s1(2, {(False, False): False, (False, True): True, (True, False): True, (True, True): True})
    gen = EsopGenerator(tt)
    assert () in gen.cofactor_table
    assert (False,) in gen.cofactor_table
    assert (True,) in gen.cofactor_table

def test_esop_generator_clause_diff_identical_s1_8_s0_38_s0_38():
    tt = _FakeTruthTable_s1(1, {(False,): False, (True,): True})
    gen = EsopGenerator(tt)
    assert gen.clause_diff('01', '01') == []

def test_esop_generator_clause_diff_multiple_positions_s1_9_s0_39_s0_39():
    tt = _FakeTruthTable_s1(1, {(False,): False, (True,): True})
    gen = EsopGenerator(tt)
    assert gen.clause_diff('0101', '1010') == [0, 1, 2, 3]

def test_esop_generator_clause_diff_single_position_s1_10_s0_40_s0_40():
    tt = _FakeTruthTable_s1(1, {(False,): False, (True,): True})
    gen = EsopGenerator(tt)
    assert gen.clause_diff('010', '000') == [1]

def test_esop_generator_combine_and_optimize_no_combinations_s1_11_s0_41_s0_41():
    tt = _FakeTruthTable_s1(1, {(False,): False, (True,): True})
    gen = EsopGenerator(tt)
    result = gen.combine_and_optimize(['00', '11'], [])
    assert set(result) == {'00', '11'}

def test_esop_generator_combine_and_optimize_merges_distance_one_s1_12_s0_42_s0_42():
    tt = _FakeTruthTable_s1(1, {(False,): False, (True,): True})
    gen = EsopGenerator(tt)
    result = gen.combine_and_optimize(['00'], ['01'])
    assert result == ['0-']

def test_esop_generator_combine_and_optimize_duplicate_not_added_s1_13_s0_43_s0_43():
    tt = _FakeTruthTable_s1(1, {(False,): False, (True,): True})
    gen = EsopGenerator(tt)
    result = gen.combine_and_optimize(['00', '0-'], ['01'])
    assert result.count('0-') == 1

def test_phase_oracle_empty_esop_returns_empty_circuit_s1_14_s0_44_s0_44():
    qc = synth_phase_oracle_from_esop([], 3)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    assert len(qc.data) == 0
    assert qc.global_phase == 0

def test_phase_oracle_dont_care_clause_adds_global_phase_s1_15_s0_45_s0_45():
    qc = synth_phase_oracle_from_esop(['---'], 3)
    assert qc.global_phase == pytest.approx(pi)
    assert len(qc.data) == 0

def test_phase_oracle_multiple_dont_care_clauses_accumulate_phase_s1_16_s0_46_s0_46():
    qc = synth_phase_oracle_from_esop(['---', '---'], 3)
    assert qc.global_phase == pytest.approx(0.0, abs=1e-09)

def test_phase_oracle_single_qubit_positive_clause_s1_17_s0_47_s0_47():
    qc = synth_phase_oracle_from_esop(['1'], 1)
    assert qc.num_qubits == 1
    assert len(qc.data) == 1
    assert qc.data[0].operation.name == 'z'

def test_phase_oracle_single_qubit_negative_clause_wraps_with_x_s1_18_s0_48_s0_48():
    qc = synth_phase_oracle_from_esop(['0'], 1)
    assert len(qc.data) == 3
    names = [inst.operation.name for inst in qc.data]
    assert names == ['x', 'z', 'x']

def test_phase_oracle_two_qubit_clause_uses_controlled_z_s1_19_s0_49_s0_49():
    qc = synth_phase_oracle_from_esop(['11'], 2)
    assert qc.num_qubits == 2
    assert len(qc.data) == 1
    op = qc.data[0].operation
    assert isinstance(op, ZGate) or op.name.startswith('cz') or 'z' in op.name.lower()

def test_phase_oracle_two_qubit_clause_with_zero_control_wraps_x_s1_20_s0_50_s0_50():
    qc = synth_phase_oracle_from_esop(['10'], 2)
    names = [inst.operation.name for inst in qc.data]
    assert names[0] == 'x'
    assert names[-1] == 'x'
    assert len(qc.data) == 3

def test_phase_oracle_three_qubit_clause_s1_21_s0_51_s0_51():
    qc = synth_phase_oracle_from_esop(['111'], 3)
    assert qc.num_qubits == 3
    assert len(qc.data) == 1

def test_phase_oracle_dont_care_mixed_with_clauses_s1_22_s0_52_s0_52():
    qc = synth_phase_oracle_from_esop(['---', '11'], 2)
    assert qc.global_phase == pytest.approx(pi)
    assert len(qc.data) == 1

def test_phase_oracle_qubit_count_matches_argument_s1_23_s0_53_s0_53():
    qc = synth_phase_oracle_from_esop(['1-'], 4)
    assert qc.num_qubits == 4

def test_bit_oracle_empty_esop_returns_empty_circuit_s1_24_s0_54_s0_54():
    qc = synth_bit_oracle_from_esop([], 3)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    assert len(qc.data) == 0

def test_bit_oracle_dont_care_clause_flips_output_qubit_s1_25_s0_55_s0_55():
    qc = synth_bit_oracle_from_esop(['---'], 3)
    assert len(qc.data) == 1
    assert qc.data[0].operation.name == 'x'
    assert qc.data[0].qubits[-1]._index == 2

def test_bit_oracle_multiple_dont_care_clauses_flip_output_twice_s1_26_s0_56_s0_56():
    qc = synth_bit_oracle_from_esop(['---', '---'], 3)
    assert len(qc.data) == 2
    assert all((inst.operation.name == 'x' for inst in qc.data))

def test_bit_oracle_single_qubit_clause_uses_controlled_x_s1_27_s0_57_s0_57():
    qc = synth_bit_oracle_from_esop(['1'], 2)
    assert qc.num_qubits == 2
    assert len(qc.data) == 1
    op = qc.data[0].operation
    assert op.name in ('cx', 'x') or 'x' in op.name.lower()

def test_bit_oracle_two_qubit_clause_uses_ccx_s1_28_s0_58_s0_58():
    qc = synth_bit_oracle_from_esop(['11'], 3)
    assert qc.num_qubits == 3
    assert len(qc.data) == 1
    op = qc.data[0].operation
    assert op.name in ('ccx', 'mcx') or 'x' in op.name.lower()

def test_bit_oracle_control_state_zero_uses_negated_control_s1_29_s0_59_s0_59():
    qc = synth_bit_oracle_from_esop(['00'], 3)
    assert len(qc.data) == 1
    op = qc.data[0].operation
    assert getattr(op, 'ctrl_state', None) == 0

def test_bit_oracle_control_state_one_uses_positive_control_s1_30_s0_60_s0_60():
    qc = synth_bit_oracle_from_esop(['11'], 3)
    op = qc.data[0].operation
    assert getattr(op, 'ctrl_state', None) == 3

def test_bit_oracle_dont_care_mixed_with_clause_s1_31_s0_61_s0_61():
    qc = synth_bit_oracle_from_esop(['---', '11'], 3)
    assert len(qc.data) == 2
    names = [inst.operation.name for inst in qc.data]
    assert 'x' in names

def test_bit_oracle_qubit_count_matches_argument_s1_32_s0_62_s0_62():
    qc = synth_bit_oracle_from_esop(['1-'], 4)
    assert qc.num_qubits == 4

def test_bit_oracle_output_qubit_is_last_s1_33_s0_63_s0_63():
    qc = synth_bit_oracle_from_esop(['1'], 3)
    inst = qc.data[0]
    qubit_indices = [q._index for q in inst.qubits]
    assert 2 in qubit_indices
    assert 0 in qubit_indices

def test_integration_esop_to_phase_oracle_s1_34_s0_64_s0_64():
    tt = _FakeTruthTable_s1(2, {(False, False): False, (False, True): False, (True, False): False, (True, True): True})
    gen = EsopGenerator(tt)
    qc = synth_phase_oracle_from_esop(gen.esop, 2)
    assert qc.num_qubits == 2
    assert len(qc.data) >= 1

def test_integration_esop_to_bit_oracle_s1_35_s0_65_s0_65():
    tt = _FakeTruthTable_s1(2, {(False, False): False, (False, True): True, (True, False): True, (True, True): False})
    gen = EsopGenerator(tt)
    qc = synth_bit_oracle_from_esop(gen.esop, 3)
    assert qc.num_qubits == 3
    assert len(qc.data) == len(gen.esop)
import pytest
from qiskit.quantum_info import Operator
from qiskit.synthesis.boolean.boolean_expression_synth import synth_phase_oracle_from_esop

def _phase_oracle_matrix(qc):
    return Operator(qc).data

def test_phase_oracle_ctrl_state_order_matters_for_three_qubit_clause_s1_1_s0_66():
    """
    For a 3-qubit clause '011', the control state for the two control
    qubits must be reversed relative to the clause string order so that
    ctrl_state positions match the qubit ordering passed to qc.append.

    The mutated version omits the reversal, producing a different unitary.
    """
    qc = synth_phase_oracle_from_esop(['011'], 3)
    mat = _phase_oracle_matrix(qc)
    expected_index = 6
    for i in range(8):
        expected = -1.0 if i == expected_index else 1.0
        assert mat[i, i] == pytest.approx(expected, abs=1e-09), f'Diagonal entry {i} mismatch: got {mat[i, i]}, expected {expected}'

def test_phase_oracle_ctrl_state_order_matters_for_four_qubit_clause_s1_2_s0_67():
    """
    For a 4-qubit clause '0101', the control state must be reversed so the
    phase is applied only to the correct basis state. The mutant applies the
    phase to a different basis state.
    """
    qc = synth_phase_oracle_from_esop(['0101'], 4)
    mat = _phase_oracle_matrix(qc)
    expected_index = 10
    for i in range(16):
        expected = -1.0 if i == expected_index else 1.0
        assert mat[i, i] == pytest.approx(expected, abs=1e-09), f'Diagonal entry {i} mismatch: got {mat[i, i]}, expected {expected}'

def test_phase_oracle_ctrl_state_order_matters_for_mixed_clause_s1_3_s0_68():
    """
    Clause '101' (q0=1, q1=0, q2=1) should apply phase only to basis state
    index 1 + 0 + 4 = 5. The mutant reverses the control ordering and applies
    the phase to a different state.
    """
    qc = synth_phase_oracle_from_esop(['101'], 3)
    mat = _phase_oracle_matrix(qc)
    expected_index = 5
    for i in range(8):
        expected = -1.0 if i == expected_index else 1.0
        assert mat[i, i] == pytest.approx(expected, abs=1e-09), f'Diagonal entry {i} mismatch: got {mat[i, i]}, expected {expected}'

# === Segment 1 ===
import pytest
from qiskit.quantum_info import Operator
from qiskit.synthesis.boolean.boolean_expression_synth import synth_bit_oracle_from_esop

def _bit_oracle_matrix(qc):
    return Operator(qc).data

def test_bit_oracle_ctrl_state_order_three_qubit_clause_s1_1():
    """
    For a 3-qubit clause '011' (q0=0, q1=1, q2=1), the bit-flip oracle
    should flip the output qubit only for the basis state where q0=0, q1=1,
    q2=1. The mutated version omits the ctrl_state reversal, so it flips
    the output for a different basis state.

    Note: the output qubit is the last qubit (index num_qubits-1), so the
    clause must not include a control on that qubit. Use a 4-qubit circuit
    with clause '011-' so controls are q0, q1, q2 and output is q3.
    """
    qc = synth_bit_oracle_from_esop(['011-'], 4)
    mat = _bit_oracle_matrix(qc)
    expected_index = 6
    flipped_index = expected_index ^ 1 << 3
    for i in range(16):
        if i == expected_index:
            assert mat[flipped_index, i] == pytest.approx(1.0, abs=1e-09)
        elif i == flipped_index:
            assert mat[expected_index, i] == pytest.approx(1.0, abs=1e-09)
        else:
            assert mat[i, i] == pytest.approx(1.0, abs=1e-09)

def test_bit_oracle_ctrl_state_order_four_qubit_clause_s1_2():
    """
    For a 5-qubit clause '0101-' (q0=0, q1=1, q2=0, q3=1, output q4),
    the bit-flip oracle should flip the output qubit (q4) only for the
    basis state where q0=0, q1=1, q2=0, q3=1. The mutant applies the flip
    to a different basis state.
    """
    qc = synth_bit_oracle_from_esop(['0101-'], 5)
    mat = _bit_oracle_matrix(qc)
    expected_index = 10
    flipped_index = expected_index ^ 1 << 4
    for i in range(32):
        if i == expected_index:
            assert mat[flipped_index, i] == pytest.approx(1.0, abs=1e-09)
        elif i == flipped_index:
            assert mat[expected_index, i] == pytest.approx(1.0, abs=1e-09)
        else:
            assert mat[i, i] == pytest.approx(1.0, abs=1e-09)

def test_bit_oracle_ctrl_state_order_mixed_clause_s1_3():
    """
    Clause '101-' (q0=1, q1=0, q2=1, output q3) should flip the output
    qubit (q3) only for basis state index 1 + 0 + 4 = 5. The mutant
    reverses the control ordering and flips a different state.
    """
    qc = synth_bit_oracle_from_esop(['101-'], 4)
    mat = _bit_oracle_matrix(qc)
    expected_index = 5
    flipped_index = expected_index ^ 1 << 3
    for i in range(16):
        if i == expected_index:
            assert mat[flipped_index, i] == pytest.approx(1.0, abs=1e-09)
        elif i == flipped_index:
            assert mat[expected_index, i] == pytest.approx(1.0, abs=1e-09)
        else:
            assert mat[i, i] == pytest.approx(1.0, abs=1e-09)
