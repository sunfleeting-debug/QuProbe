# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import ZGate, XGate
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator, synth_phase_oracle_from_esop, synth_bit_oracle_from_esop

class _TruthTable:
    """Minimal truth table supporting __getitem__ with a tuple of bools."""

    def __init__(self, num_bits, values):
        self.num_bits = num_bits
        self._values = values

    def __getitem__(self, assignment):
        return self._values[tuple(assignment)]

def _make_tt(num_bits, func):
    """Build a truth table from a python function on tuples of bools."""
    values = {}
    for bits in itertools_product(num_bits):
        values[bits] = bool(func(bits))
    return _TruthTable(num_bits, values)

def itertools_product(n):
    import itertools
    return list(itertools.product([False, True], repeat=n))

def test_esop_generator_constant_false_s0_1():
    """Constant-false function yields empty ESOP."""
    tt = _make_tt(2, lambda b: False)
    gen = EsopGenerator(tt)
    assert gen.esop == []

def test_esop_generator_constant_true_s0_2():
    """Constant-true function yields a single all-don't-care clause."""
    tt = _make_tt(3, lambda b: True)
    gen = EsopGenerator(tt)
    assert gen.esop == ['---']

def test_esop_generator_single_minterm_s0_3():
    """A single minterm should produce exactly one clause with no don't-cares."""
    tt = _make_tt(2, lambda b: b[0] and b[1])
    gen = EsopGenerator(tt)
    assert gen.esop == ['11']

def test_esop_generator_single_minterm_negated_s0_4():
    """f(a,b) = NOT a AND b -> clause '01'."""
    tt = _make_tt(2, lambda b: not b[0] and b[1])
    gen = EsopGenerator(tt)
    assert gen.esop == ['01']

def test_esop_generator_esop_evaluates_to_truth_table_s0_5():
    """The generated ESOP must reproduce the original truth table exactly."""

    def func(b):
        return b[0] and b[1] or (b[2] and (not b[0]))
    tt = _make_tt(3, func)
    gen = EsopGenerator(tt)
    for bits in itertools_product(3):
        val = False
        for clause in gen.esop:
            clause_val = True
            for bit_char, b in zip(clause, bits):
                if bit_char == '-':
                    continue
                expected = bit_char == '1'
                if b != expected:
                    clause_val = False
                    break
            val ^= clause_val
        assert val == func(bits), f'ESOP mismatch at {bits}'

def test_esop_generator_cofactor_table_populated_s0_6():
    """The cofactor table should be populated for all partial assignments."""
    tt = _make_tt(2, lambda b: b[0] or b[1])
    gen = EsopGenerator(tt)
    assert () in gen.cofactor_table
    assert (False,) in gen.cofactor_table
    assert (True,) in gen.cofactor_table

def test_clause_diff_identical_s0_7():
    gen = EsopGenerator(_make_tt(1, lambda b: False))
    assert gen.clause_diff('10', '10') == []

def test_clause_diff_single_position_s0_8():
    gen = EsopGenerator(_make_tt(1, lambda b: False))
    assert gen.clause_diff('10', '11') == [1]

def test_clause_diff_multiple_positions_s0_9():
    gen = EsopGenerator(_make_tt(1, lambda b: False))
    assert gen.clause_diff('100', '011') == [0, 1, 2]

def test_combine_and_optimize_merges_distance_one_s0_10():
    gen = EsopGenerator(_make_tt(1, lambda b: False))
    result = gen.combine_and_optimize(['10'], ['11'])
    assert result == ['1-']

def test_combine_and_optimize_no_merge_s0_11():
    gen = EsopGenerator(_make_tt(1, lambda b: False))
    result = gen.combine_and_optimize(['00'], ['11'])
    assert sorted(result) == sorted(['00', '11'])

def test_combine_and_optimize_cascading_s0_12():
    """Merging should cascade: 00,01,10,11 -> '--'."""
    gen = EsopGenerator(_make_tt(1, lambda b: False))
    result = gen.combine_and_optimize(['00', '01'], ['10', '11'])
    assert result == ['--']

def test_phase_oracle_empty_esop_identity_s0_13():
    """Empty ESOP -> identity circuit (no phase)."""
    qc = synth_phase_oracle_from_esop([], 3)
    assert qc.num_qubits == 3
    op = Operator(qc)
    assert np.allclose(op.data, np.eye(8))

def test_phase_oracle_global_phase_clause_s0_14():
    """A clause of all don't-cares adds a global phase of pi."""
    qc = synth_phase_oracle_from_esop(['---'], 3)
    assert qc.num_qubits == 3
    assert np.isclose(qc.global_phase, np.pi)
    op = Operator(qc)
    assert np.allclose(op.data, -np.eye(8))

def test_phase_oracle_single_qubit_z_s0_15():
    """Clause '1' on a single qubit -> Z gate."""
    qc = synth_phase_oracle_from_esop(['1'], 1)
    op = Operator(qc)
    assert np.allclose(op.data, np.diag([1, -1]))

def test_phase_oracle_single_qubit_xzx_s0_16():
    """Clause '0' on a single qubit -> X Z X = -Z."""
    qc = synth_phase_oracle_from_esop(['0'], 1)
    op = Operator(qc)
    assert np.allclose(op.data, np.diag([-1, 1]))

def test_phase_oracle_two_qubit_controlled_z_s0_17():
    """Clause '11' on two qubits -> CZ (phase -1 on |11>)."""
    qc = synth_phase_oracle_from_esop(['11'], 2)
    op = Operator(qc)
    expected = np.diag([1, 1, 1, -1])
    assert np.allclose(op.data, expected)

def test_phase_oracle_xor_truth_table_s0_18():
    """XOR phase oracle: -1 on states where a != b."""
    tt = _make_tt(2, lambda b: b[0] != b[1])
    gen = EsopGenerator(tt)
    qc = synth_phase_oracle_from_esop(gen.esop, 2)
    op = Operator(qc)
    expected = np.diag([1, -1, -1, 1])
    assert np.allclose(op.data, expected)

def test_bit_oracle_empty_esop_identity_s0_19():
    qc = synth_bit_oracle_from_esop([], 3)
    assert qc.num_qubits == 3
    op = Operator(qc)
    assert np.allclose(op.data, np.eye(8))

def test_bit_oracle_is_permutation_s0_20():
    """Bit oracle must be a permutation (unitary with entries 0/1)."""
    tt = _make_tt(3, lambda b: b[0] ^ b[1] ^ b[2])
    gen = EsopGenerator(tt)
    qc = synth_bit_oracle_from_esop(gen.esop, 4)
    op = Operator(qc)
    assert np.allclose(np.abs(op.data), (np.abs(op.data) > 0.5).astype(float))
    assert np.allclose(op.data.sum(axis=0), 1.0)
    assert np.allclose(op.data.sum(axis=1), 1.0)

def test_phase_oracle_is_diagonal_unitary_s0_21():
    """Phase oracle must be diagonal with entries +/-1."""
    tt = _make_tt(3, lambda b: b[0] ^ b[1] ^ b[2])
    gen = EsopGenerator(tt)
    qc = synth_phase_oracle_from_esop(gen.esop, 3)
    op = Operator(qc)
    diag = np.diag(op.data)
    assert np.allclose(np.abs(diag), 1.0)
    off = op.data - np.diag(diag)
    assert np.allclose(off, 0.0)

def test_phase_oracle_three_qubit_ccz_s0_22():
    """Clause '111' on 3 qubits -> CCZ (phase -1 only on |111>)."""
    qc = synth_phase_oracle_from_esop(['111'], 3)
    op = Operator(qc)
    expected = np.eye(8)
    expected[7, 7] = -1.0
    assert np.allclose(op.data, expected)

def test_phase_oracle_multiple_clauses_compose_s0_23():
    """Two clauses should XOR their phase contributions."""
    qc = synth_phase_oracle_from_esop(['10', '01'], 2)
    op = Operator(qc)
    expected = np.diag([1, -1, -1, 1])
    assert np.allclose(op.data, expected)

def test_esop_generator_three_bit_full_truth_table_s0_24():
    """Verify ESOP correctness for a 3-bit function with many minterms."""

    def func(b):
        return b[0] and b[1] and b[2] or (not b[0] and b[1])
    tt = _make_tt(3, func)
    gen = EsopGenerator(tt)
    for bits in itertools_product(3):
        val = False
        for clause in gen.esop:
            clause_val = True
            for bit_char, b in zip(clause, bits):
                if bit_char == '-':
                    continue
                if b != (bit_char == '1'):
                    clause_val = False
                    break
            val ^= clause_val
        assert val == func(bits)

def test_esop_generator_num_qubits_consistency_s0_25():
    """All clauses should have length equal to num_bits."""
    tt = _make_tt(4, lambda b: b[0] ^ b[1] ^ b[2] ^ b[3])
    gen = EsopGenerator(tt)
    for clause in gen.esop:
        assert len(clause) == 4

# === Segment 1 ===
import itertools
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator, synth_phase_oracle_from_esop, synth_bit_oracle_from_esop

class _TruthTable_s1:
    """Minimal truth table supporting __getitem__ with a tuple of bools."""

    def __init__(self, num_bits, values):
        self.num_bits = num_bits
        self._values = values

    def __getitem__(self, assignment):
        return self._values[tuple(assignment)]

def _make_tt_s1(num_bits, func):
    """Build a truth table from a python function on tuples of bools."""
    values = {}
    for bits in itertools.product([False, True], repeat=num_bits):
        values[bits] = bool(func(bits))
    return _TruthTable_s1(num_bits, values)

def _bits_to_index(bits):
    """Convert tuple of bools (bits[0] = qubit 0 = LSB) to state index."""
    idx = 0
    for i, b in enumerate(bits):
        if b:
            idx |= 1 << i
    return idx

def _eval_esop(esop, bits):
    """Evaluate an ESOP (list of clause strings) on a bit assignment."""
    result = False
    for clause in esop:
        match = True
        for pos, ch in enumerate(clause):
            if ch == '-':
                continue
            want = ch == '1'
            if bits[pos] != want:
                match = False
                break
        if match:
            result = not result
    return result

def test_esop_generator_xor_uses_dont_care_s1_1():
    """XOR of two variables produces an ESOP covering exactly the true minterms."""
    tt = _make_tt_s1(2, lambda b: b[0] != b[1])
    gen = EsopGenerator(tt)
    assert len(gen.esop) >= 1
    for bits in itertools.product([False, True], repeat=2):
        expected = bits[0] != bits[1]
        actual = _eval_esop(gen.esop, bits)
        assert actual == expected, f'ESOP mismatch at {bits}: {gen.esop}'

def test_phase_oracle_two_qubit_control_zero_s1_2():
    """Clause '01' -> phase -1 on the state where qubit0=0, qubit1=1 (index 2)."""
    qc = synth_phase_oracle_from_esop(['01'], 2)
    op = Operator(qc)
    expected = np.diag([1, 1, -1, 1])
    assert np.allclose(op.data, expected)

def test_phase_oracle_matches_truth_table_s1_3():
    """Phase oracle should apply -1 exactly on the true minterms."""

    def func(b):
        return b[0] and b[1] or (b[2] and (not b[0]))
    tt = _make_tt_s1(3, func)
    gen = EsopGenerator(tt)
    qc = synth_phase_oracle_from_esop(gen.esop, 3)
    op = Operator(qc)
    for bits in itertools.product([False, True], repeat=3):
        idx = _bits_to_index(bits)
        expected = -1.0 if func(bits) else 1.0
        assert np.isclose(op.data[idx, idx], expected), f'mismatch at {bits}'

def test_bit_oracle_global_clause_flips_output_s1_4():
    """All-don't-care clause flips the output qubit unconditionally."""
    qc = synth_bit_oracle_from_esop(['---'], 3)
    op = Operator(qc)
    expected = np.zeros((8, 8))
    for i in range(8):
        expected[i ^ 4, i] = 1.0
    assert np.allclose(op.data, expected)

def test_bit_oracle_single_control_s1_5():
    """Clause '1-' on 2 qubits: flip output (qubit 1) when qubit 0 is 1."""
    qc = synth_bit_oracle_from_esop(['1-'], 2)
    op = Operator(qc)
    expected = np.zeros((4, 4))
    for i in range(4):
        q0 = i & 1
        q1 = i >> 1 & 1
        if q0 == 1:
            j = q0 | (q1 ^ 1) << 1
        else:
            j = i
        expected[j, i] = 1.0
    assert np.allclose(op.data, expected)
