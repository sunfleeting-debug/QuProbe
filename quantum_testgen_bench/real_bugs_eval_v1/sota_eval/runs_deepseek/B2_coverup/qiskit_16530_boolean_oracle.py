# === Segment 0 ===
from math import pi
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import ZGate
from qiskit.synthesis.boolean.boolean_expression_synth import synth_phase_oracle_from_esop

def test_synth_phase_oracle_from_esop_empty_clause_s0_1():
    """A clause with only don't-cares should add a global phase of pi."""
    qc = synth_phase_oracle_from_esop(['--'], 2)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    assert qc.global_phase == pi
    assert len(qc.data) == 0

def test_synth_phase_oracle_from_esop_single_qubit_one_s0_2():
    """Single-qubit clause with control state '1' should just be a Z gate."""
    qc = synth_phase_oracle_from_esop(['1'], 1)
    assert qc.num_qubits == 1
    assert len(qc.data) == 1
    assert qc.data[0].operation.name == 'z'
    assert qc.data[0].qubits == (qc.qubits[0],)

def test_synth_phase_oracle_from_esop_single_qubit_zero_s0_3():
    """Single-qubit clause with control state '0' should be X Z X."""
    qc = synth_phase_oracle_from_esop(['0'], 1)
    assert qc.num_qubits == 1
    assert len(qc.data) == 3
    names = [inst.operation.name for inst in qc.data]
    assert names == ['x', 'z', 'x']
    for inst in qc.data:
        assert inst.qubits == (qc.qubits[0],)

def test_synth_phase_oracle_from_esop_multi_qubit_control_state_ends_with_one_s0_4():
    """Multi-qubit clause ending in '1' should not add X gates around the controlled-Z."""
    qc = synth_phase_oracle_from_esop(['11'], 2)
    assert qc.num_qubits == 2
    assert len(qc.data) == 1
    inst = qc.data[0]
    assert inst.operation.name == 'cz'
    assert inst.qubits == (qc.qubits[0], qc.qubits[1])

def test_synth_phase_oracle_from_esop_multi_qubit_control_state_ends_with_zero_s0_5():
    """Multi-qubit clause ending in '0' should wrap the controlled-Z with X gates on the target."""
    qc = synth_phase_oracle_from_esop(['10'], 2)
    assert qc.num_qubits == 2
    assert len(qc.data) == 3
    names = [inst.operation.name for inst in qc.data]
    assert names == ['x', 'cz', 'x']
    assert qc.data[0].qubits == (qc.qubits[1],)
    assert qc.data[2].qubits == (qc.qubits[1],)
    assert qc.data[1].qubits == (qc.qubits[0], qc.qubits[1])

def test_synth_phase_oracle_from_esop_multi_qubit_with_dont_care_s0_6():
    """Clauses with don't-cares should only use the specified qubits."""
    qc = synth_phase_oracle_from_esop(['1-0'], 3)
    assert qc.num_qubits == 3
    assert len(qc.data) == 3
    names = [inst.operation.name for inst in qc.data]
    assert names == ['x', 'cz', 'x']
    assert qc.data[0].qubits == (qc.qubits[2],)
    assert qc.data[1].qubits == (qc.qubits[0], qc.qubits[2])
    assert qc.data[2].qubits == (qc.qubits[2],)

def test_synth_phase_oracle_from_esop_multiple_clauses_s0_7():
    """Multiple clauses should be combined in order, including empty and single-qubit clauses."""
    qc = synth_phase_oracle_from_esop(['--', '1', '11'], 2)
    assert qc.num_qubits == 2
    assert qc.global_phase == pi
    names = [inst.operation.name for inst in qc.data]
    assert names == ['z', 'cz']
    assert qc.data[0].qubits == (qc.qubits[0],)
    assert qc.data[1].qubits == (qc.qubits[0], qc.qubits[1])

def test_synth_phase_oracle_from_esop_three_qubit_control_s0_8():
    """Three-qubit clause should produce a controlled-controlled-Z gate."""
    qc = synth_phase_oracle_from_esop(['111'], 3)
    assert qc.num_qubits == 3
    assert len(qc.data) == 1
    inst = qc.data[0]
    assert inst.operation.name == 'ccz'
    assert inst.qubits == (qc.qubits[0], qc.qubits[1], qc.qubits[2])

def test_synth_phase_oracle_from_esop_three_qubit_control_ends_with_zero_s0_9():
    """Three-qubit clause ending in '0' should wrap the controlled-controlled-Z with X gates."""
    qc = synth_phase_oracle_from_esop(['110'], 3)
    assert qc.num_qubits == 3
    assert len(qc.data) == 3
    names = [inst.operation.name for inst in qc.data]
    assert names == ['x', 'ccz', 'x']
    assert qc.data[0].qubits == (qc.qubits[2],)
    assert qc.data[1].qubits == (qc.qubits[0], qc.qubits[1], qc.qubits[2])
    assert qc.data[2].qubits == (qc.qubits[2],)

# === Segment 1 ===
import pytest
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator

def test_combine_and_optimize_merges_distance_one_clauses_s1_1():
    """Exercise the full while-loop body: merge two clauses differing in one position."""
    gen = EsopGenerator.__new__(EsopGenerator)
    clauses_1 = ['1-0']
    clauses_2 = ['1-1']
    result = gen.combine_and_optimize(clauses_1, clauses_2)
    assert result == ['1--']
    assert clauses_1 == ['1-0']
    assert clauses_2 == ['1-1']

def test_combine_and_optimize_no_merge_when_distance_not_one_s1_2():
    """Exercise the loop when no pair has distance 1 (something_changed stays False)."""
    gen = EsopGenerator.__new__(EsopGenerator)
    clauses_1 = ['1-0']
    clauses_2 = ['0-1']
    result = gen.combine_and_optimize(clauses_1, clauses_2)
    assert sorted(result) == sorted(['1-0', '0-1'])
    assert len(result) == 2

def test_combine_and_optimize_skips_existing_new_clause_s1_3():
    """Exercise the branch where new_clause is already present in combined_clauses."""
    gen = EsopGenerator.__new__(EsopGenerator)
    clauses_1 = ['1-0', '1--']
    clauses_2 = ['1-1']
    result = gen.combine_and_optimize(clauses_1, clauses_2)
    assert sorted(result) == sorted(['1-0', '1--', '1-1'])
    assert len(result) == 3

def test_combine_and_optimize_multiple_iterations_s1_4():
    """Exercise multiple while-loop iterations (something_changed True more than once)."""
    gen = EsopGenerator.__new__(EsopGenerator)
    clauses_1 = ['1-0', '1-1']
    clauses_2 = ['0--']
    result = gen.combine_and_optimize(clauses_1, clauses_2)
    assert result == ['---']
    assert clauses_1 == ['1-0', '1-1']
    assert clauses_2 == ['0--']

def test_combine_and_optimize_empty_inputs_s1_5():
    """Exercise the loop with empty clause lists."""
    gen = EsopGenerator.__new__(EsopGenerator)
    result = gen.combine_and_optimize([], [])
    assert result == []

# === Segment 2 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit.synthesis.boolean.boolean_expression_synth import synth_bit_oracle_from_esop

def test_synth_bit_oracle_from_esop_empty_clause_s2_1():
    """Test the branch where a clause has no non-don't-care bits (all '-')."""
    esop = ['---']
    num_qubits = 4
    qc = synth_bit_oracle_from_esop(esop, num_qubits)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_qubits
    assert qc.count_ops().get('x', 0) == 1
    x_gate_qubits = [tuple((qc.find_bit(q).index for q in instr.qubits)) for instr in qc.data if instr.operation.name == 'x']
    assert x_gate_qubits == [(num_qubits - 1,)]

def test_synth_bit_oracle_from_esop_nonempty_clause_s2_2():
    """Test the branch where a clause has at least one non-don't-care bit."""
    esop = ['01-1']
    num_qubits = 5
    qc = synth_bit_oracle_from_esop(esop, num_qubits)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_qubits
    assert len(qc.data) == 1
    instr = qc.data[0]
    assert instr.operation.name.startswith('mcx')
    qubit_indices = tuple((qc.find_bit(q).index for q in instr.qubits))
    assert qubit_indices == (0, 1, 3, 4)

def test_synth_bit_oracle_from_esop_mixed_clauses_s2_3():
    """Test a mix of empty and non-empty clauses to exercise both branches."""
    esop = ['---', '1-0', '--1']
    num_qubits = 4
    qc = synth_bit_oracle_from_esop(esop, num_qubits)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == num_qubits
    assert qc.count_ops().get('x', 0) == 1
    assert len(qc.data) == 3
    controlled_x_count = sum((1 for instr in qc.data if instr.operation.name.startswith(('mcx', 'ccx', 'cx'))))
    assert controlled_x_count == 2

def test_synth_bit_oracle_from_esop_semantics_s2_4():
    """Verify the oracle flips the output qubit when the boolean function is true."""
    esop = ['1-', '-1']
    num_qubits = 3
    qc = synth_bit_oracle_from_esop(esop, num_qubits)
    for x0 in (0, 1):
        for x1 in (0, 1):
            expected_flip = x0 ^ x1
            init = QuantumCircuit(num_qubits)
            if x0:
                init.x(0)
            if x1:
                init.x(1)
            full = init.compose(qc)
            sv = Statevector.from_instruction(full)
            probs = sv.probabilities_dict()
            assert len(probs) == 1
            state_str = next(iter(probs))
            out_bit = int(state_str[0])
            assert out_bit == expected_flip, f'Input ({x0},{x1}): expected output {expected_flip}, got {out_bit}'

# === Segment 3 ===
import pytest
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator

class _FakeTruthTable:
    """Minimal stand-in for the truth table object used by EsopGenerator."""

    def __init__(self, num_bits, values):
        self.num_bits = num_bits
        self._values = values

    def __getitem__(self, assignment):
        index = 0
        for bit in assignment:
            index = index << 1 | int(bool(bit))
        return self._values[index]

def _make_generator(monkeypatch, truth_table):
    """Construct an EsopGenerator without running the full synthesis."""
    original_generate_esop = EsopGenerator.generate_esop

    def _noop_generate_esop(self, assignment):
        return []
    monkeypatch.setattr(EsopGenerator, 'generate_esop', _noop_generate_esop)
    try:
        gen = EsopGenerator(truth_table)
    finally:
        monkeypatch.setattr(EsopGenerator, 'generate_esop', original_generate_esop)
    return gen

def test_generate_esop_full_assignment_true_and_false_s3_1(monkeypatch):
    """Exercise the base case (lines 58-62) for both True and False outcomes."""
    truth_table = _FakeTruthTable(2, [False, True, True, False])
    gen = _make_generator(monkeypatch, truth_table)
    result_true = gen.generate_esop((False, True))
    assert result_true == ['--']
    result_false = gen.generate_esop((False, False))
    assert result_false == []
    gen.cofactor_table.clear()

def test_generate_esop_recursive_branches_s3_2(monkeypatch):
    """Exercise the recursive branch (lines 63-76) of generate_esop."""
    truth_table = _FakeTruthTable(2, [False, True, True, True])
    gen = _make_generator(monkeypatch, truth_table)
    result = gen.generate_esop(())
    assert isinstance(result, list)
    assert () in gen.cofactor_table
    assert gen.cofactor_table[()] == result
    result_partial = gen.generate_esop((True,))
    assert isinstance(result_partial, list)
    assert (True,) in gen.cofactor_table
    assert gen.cofactor_table[True,] == result_partial
    gen.cofactor_table.clear()

def test_generate_esop_partial_assignment_returns_cofactor_s3_3(monkeypatch):
    """Verify line 76 returns the cached cofactor table entry."""
    truth_table = _FakeTruthTable(1, [False, True])
    gen = _make_generator(monkeypatch, truth_table)
    gen.cofactor_table[()] = ['-']
    result = gen.generate_esop(())
    assert result == gen.cofactor_table[()]
    assert isinstance(result, list)
    gen.cofactor_table.clear()
