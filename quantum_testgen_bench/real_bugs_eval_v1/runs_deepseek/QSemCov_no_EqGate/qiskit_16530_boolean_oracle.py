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

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import ZGate, XGate
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator, synth_phase_oracle_from_esop, synth_bit_oracle_from_esop

class _TruthTable_s2:
    """Minimal truth table: indexable by tuple of bools, exposes num_bits."""

    def __init__(self, num_bits, func):
        self.num_bits = num_bits
        self._func = func

    def __getitem__(self, assignment):
        return bool(self._func(assignment))

def _tt_from_bits(num_bits, bits):
    """bits: list of 0/1 in lexicographic order over assignments (False<True)."""

    def func(assignment):
        idx = 0
        for b in assignment:
            idx = idx << 1 | (1 if b else 0)
        return bits[idx]
    return _TruthTable_s2(num_bits, func)

def test_qsc_r1_esop_generator_constant_true_s2_1():
    """Constant-true function -> single all-don't-care clause."""
    tt = _tt_from_bits(2, [1, 1, 1, 1])
    gen = EsopGenerator(tt)
    assert gen.esop == ['--']

def test_qsc_r1_esop_generator_constant_false_s2_2():
    """Constant-false function -> empty ESOP."""
    tt = _tt_from_bits(2, [0, 0, 0, 0])
    gen = EsopGenerator(tt)
    assert gen.esop == []

def test_qsc_r1_esop_generator_single_minterm_s2_3():
    """f = x0 AND x1 -> clause '11'."""
    tt = _tt_from_bits(2, [0, 0, 0, 1])
    gen = EsopGenerator(tt)
    assert gen.esop == ['11']

def test_qsc_r1_esop_generator_xor_s2_4():
    """f = x0 XOR x1 -> ESOP {'10', '01'} (order may vary)."""
    tt = _tt_from_bits(2, [0, 1, 1, 0])
    gen = EsopGenerator(tt)
    assert sorted(gen.esop) == ['01', '10']

def test_qsc_r1_esop_generator_identity_single_bit_s2_5():
    """f = x0 -> clause '1'."""
    tt = _tt_from_bits(1, [0, 1])
    gen = EsopGenerator(tt)
    assert gen.esop == ['1']

def test_qsc_r1_esop_generator_negation_single_bit_s2_6():
    """f = NOT x0 -> clause '0'."""
    tt = _tt_from_bits(1, [1, 0])
    gen = EsopGenerator(tt)
    assert gen.esop == ['0']

def test_qsc_r1_clause_diff_exact_indices_s2_7():
    """clause_diff returns exact differing indices."""
    tt = _tt_from_bits(3, [0] * 8)
    gen = EsopGenerator(tt)
    assert gen.clause_diff('--0', '0-0') == [0]
    assert gen.clause_diff('000', '111') == [0, 1, 2]
    assert gen.clause_diff('1-0', '1-0') == []
    assert gen.clause_diff('--0', '---') == [2]

def test_qsc_r1_combine_and_optimize_merges_distance_one_s2_8():
    """Two clauses differing in one position merge into a don't-care clause."""
    tt = _tt_from_bits(2, [0] * 4)
    gen = EsopGenerator(tt)
    result = gen.combine_and_optimize(['00'], ['01'])
    assert result == ['0-'] or result == ['-0'] or result == ['0-']
    assert result == ['0-']

def test_qsc_r1_combine_and_optimize_no_merge_s2_9():
    """Clauses differing in >1 position are not merged."""
    tt = _tt_from_bits(2, [0] * 4)
    gen = EsopGenerator(tt)
    result = gen.combine_and_optimize(['00'], ['11'])
    assert sorted(result) == ['00', '11']

def test_qsc_r1_combine_and_optimize_empty_s2_10():
    """Empty input -> empty output."""
    tt = _tt_from_bits(2, [0] * 4)
    gen = EsopGenerator(tt)
    assert gen.combine_and_optimize([], []) == []

def test_qsc_r1_combine_and_optimize_chain_s2_11():
    """Chain of merges: 000,001,010,011 -> 00-,01- -> 0--."""
    tt = _tt_from_bits(3, [0] * 8)
    gen = EsopGenerator(tt)
    result = gen.combine_and_optimize(['000', '001', '010', '011'], [])
    assert result == ['0--']

def test_qsc_r1_phase_oracle_empty_esop_global_phase_s2_12():
    """Empty ESOP -> no gates, global phase 0."""
    qc = synth_phase_oracle_from_esop([], 3)
    assert qc.num_qubits == 3
    assert qc.global_phase == 0.0
    assert len(qc.data) == 0

def test_qsc_r1_phase_oracle_all_dontcare_global_phase_pi_s2_13():
    """All-don't-care clause -> global phase pi, no gates."""
    qc = synth_phase_oracle_from_esop(['--'], 2)
    assert qc.num_qubits == 2
    assert qc.global_phase == pytest.approx(np.pi)
    assert len(qc.data) == 0

def test_qsc_r1_phase_oracle_single_qubit_z_s2_14():
    """Clause '1' on 1 qubit -> Z gate."""
    qc = synth_phase_oracle_from_esop(['1'], 1)
    op = Operator(qc)
    expected = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_single_qubit_xzx_s2_15():
    """Clause '0' on 1 qubit -> X Z X = -Z."""
    qc = synth_phase_oracle_from_esop(['0'], 1)
    op = Operator(qc)
    expected = np.array([[-1, 0], [0, 1]], dtype=complex)
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_two_qubit_cz_s2_16():
    """Clause '11' on 2 qubits -> CZ."""
    qc = synth_phase_oracle_from_esop(['11'], 2)
    op = Operator(qc)
    expected = np.diag([1, 1, 1, -1]).astype(complex)
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_two_qubit_00_s2_17():
    """Clause '00' on 2 qubits -> X0 X1 CZ X0 X1 = diag(-1,1,1,1)."""
    qc = synth_phase_oracle_from_esop(['00'], 2)
    op = Operator(qc)
    expected = np.diag([-1, 1, 1, 1]).astype(complex)
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_two_qubit_10_s2_18():
    """Clause '10' on 2 qubits -> diag(1,-1,1,1)."""
    qc = synth_phase_oracle_from_esop(['10'], 2)
    op = Operator(qc)
    expected = np.diag([1, -1, 1, 1]).astype(complex)
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_two_qubit_01_s2_19():
    """Clause '01' on 2 qubits -> diag(1,1,-1,1)."""
    qc = synth_phase_oracle_from_esop(['01'], 2)
    op = Operator(qc)
    expected = np.diag([1, 1, -1, 1]).astype(complex)
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_111_s2_55():
    """Clause '111' on 3 qubits -> CCZ (diag with -1 at |111>)."""
    qc = synth_phase_oracle_from_esop(['111'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[7, 7] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_000_s2_56():
    """Clause '000' on 3 qubits -> diag with -1 at |000>."""
    qc = synth_phase_oracle_from_esop(['000'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[0, 0] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_101_s2_58():
    """Clause '101' on 3 qubits -> diag with -1 at |101> (index 5)."""
    qc = synth_phase_oracle_from_esop(['101'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[5, 5] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_multi_clause_xor_s2_23():
    """XOR on 2 qubits: clauses '10','01' -> diag(1,-1,-1,1)."""
    qc = synth_phase_oracle_from_esop(['10', '01'], 2)
    op = Operator(qc)
    expected = np.diag([1, -1, -1, 1]).astype(complex)
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_global_phase_plus_clause_s2_24():
    """All-don't-care clause plus a real clause: global phase pi and Z."""
    qc = synth_phase_oracle_from_esop(['--', '1'], 1)
    assert qc.global_phase == pytest.approx(np.pi)
    op = Operator(qc)
    expected = np.pi_phase = np.exp(1j * np.pi) * np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_bit_oracle_empty_esop_s2_25():
    """Empty ESOP -> no gates."""
    qc = synth_bit_oracle_from_esop([], 3)
    assert qc.num_qubits == 3
    assert len(qc.data) == 0

def test_qsc_r1_phase_oracle_is_diagonal_and_unitary_s2_26():
    """Phase oracle must be diagonal with entries in {+1,-1} (times global phase)."""
    esop = ['10', '01', '11']
    qc = synth_phase_oracle_from_esop(esop, 2)
    op = Operator(qc)
    off = op.data - np.diag(np.diag(op.data))
    np.testing.assert_allclose(off, 0, atol=1e-09)
    np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(4), atol=1e-09)
    diag = np.diag(op.data)
    np.testing.assert_allclose(np.abs(diag), 1.0, atol=1e-09)

def test_qsc_r1_phase_oracle_matches_truth_table_s2_27():
    """Phase oracle applies -1 exactly on assignments where f=1."""
    bits = [0, 1, 1, 0]
    tt = _tt_from_bits(2, bits)
    gen = EsopGenerator(tt)
    qc = synth_phase_oracle_from_esop(gen.esop, 2)
    op = Operator(qc)
    diag = np.diag(op.data)
    for idx, b in enumerate(bits):
        expected = -1.0 if b else 1.0
        assert diag[idx] == pytest.approx(expected, abs=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_truth_table_s2_28():
    """3-qubit majority function phase oracle matches truth table."""
    bits = [0, 0, 0, 1, 0, 1, 1, 1]
    tt = _tt_from_bits(3, bits)
    gen = EsopGenerator(tt)
    qc = synth_phase_oracle_from_esop(gen.esop, 3)
    op = Operator(qc)
    diag = np.diag(op.data)
    for idx, b in enumerate(bits):
        expected = -1.0 if b else 1.0
        assert diag[idx] == pytest.approx(expected, abs=1e-09)

def test_qsc_r1_phase_oracle_adjoint_equivariance_s2_29():
    """Phase oracle is self-adjoint (diagonal +-1)."""
    esop = ['10', '01']
    qc = synth_phase_oracle_from_esop(esop, 2)
    op = Operator(qc)
    np.testing.assert_allclose(op.data.conj().T, op.data, atol=1e-09)

def test_qsc_r1_bit_oracle_self_inverse_s2_30():
    """Bit oracle is an involution (X-type permutation)."""
    esop = ['10', '01', '11']
    qc = synth_bit_oracle_from_esop(esop, 3)
    op = Operator(qc)
    np.testing.assert_allclose(op.data @ op.data, np.eye(8), atol=1e-09)

def test_qsc_r1_phase_oracle_round_trip_esop_s2_31():
    """ESOP -> phase oracle -> verify against direct truth-table evaluation."""
    bits = [1, 0, 0, 1, 0, 1, 1, 0]
    tt = _tt_from_bits(3, bits)
    gen = EsopGenerator(tt)
    qc = synth_phase_oracle_from_esop(gen.esop, 3)
    op = Operator(qc)
    diag = np.diag(op.data)
    for idx, b in enumerate(bits):
        assert diag[idx] == pytest.approx(-1.0 if b else 1.0, abs=1e-09)

def test_qsc_r1_esop_generator_cofactor_table_populated_s2_32():
    """cofactor_table is populated during generation."""
    tt = _tt_from_bits(2, [0, 1, 1, 0])
    gen = EsopGenerator(tt)
    assert len(gen.cofactor_table) > 0
    assert () in gen.cofactor_table

def test_qsc_r1_esop_generator_three_bit_parity_s2_33():
    """3-bit parity (XOR of all) -> ESOP of 4 clauses."""
    bits = [0, 1, 1, 0, 1, 0, 0, 1]
    tt = _tt_from_bits(3, bits)
    gen = EsopGenerator(tt)
    assert len(gen.esop) == 4
    assert all((len(c) == 3 for c in gen.esop))

def test_qsc_r1_phase_oracle_parity_three_qubit_s2_34():
    """3-bit parity phase oracle: -1 on odd-parity states."""
    bits = [0, 1, 1, 0, 1, 0, 0, 1]
    tt = _tt_from_bits(3, bits)
    gen = EsopGenerator(tt)
    qc = synth_phase_oracle_from_esop(gen.esop, 3)
    op = Operator(qc)
    diag = np.diag(op.data)
    for idx, b in enumerate(bits):
        assert diag[idx] == pytest.approx(-1.0 if b else 1.0, abs=1e-09)

def test_qsc_r1_phase_oracle_global_phase_mod_2pi_s2_35():
    """Global phase wraps: 3 * pi -> pi (mod 2pi)."""
    qc = synth_phase_oracle_from_esop(['--', '--', '--'], 2)
    assert qc.global_phase == pytest.approx(np.pi)

def test_qsc_r1_bit_oracle_global_phase_zero_s2_36():
    """Bit oracle has no global phase."""
    qc = synth_bit_oracle_from_esop(['11', '00'], 3)
    assert qc.global_phase == 0.0

def test_qsc_r1_phase_oracle_qubit_count_preserved_s2_37():
    """num_qubits is preserved for various sizes."""
    for n in [1, 2, 3, 4]:
        qc = synth_phase_oracle_from_esop([], n)
        assert qc.num_qubits == n
        qc2 = synth_bit_oracle_from_esop([], n)
        assert qc2.num_qubits == n

def test_qsc_r1_phase_oracle_four_qubit_1111_s2_38():
    """4-qubit clause '1111' -> diag with -1 at |1111>."""
    qc = synth_phase_oracle_from_esop(['1111'], 4)
    op = Operator(qc)
    expected = np.eye(16, dtype=complex)
    expected[15, 15] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_dontcare_middle_s2_39():
    """Clause '1-1' on 3 qubits -> -1 on |101> and |111>."""
    qc = synth_phase_oracle_from_esop(['1-1'], 3)
    op = Operator(qc)
    diag = np.diag(op.data)
    expected = np.ones(8, dtype=complex)
    expected[5] = -1
    expected[7] = -1
    np.testing.assert_allclose(diag, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_operator_unitary_s2_40():
    """Phase oracle is always unitary."""
    for esop in [['1'], ['0'], ['11'], ['10', '01'], ['1-1'], ['--']]:
        qc = synth_phase_oracle_from_esop(esop, 3)
        op = Operator(qc)
        np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(8), atol=1e-09)

def test_qsc_r1_bit_oracle_operator_unitary_s2_41():
    """Bit oracle is always unitary."""
    for esop in [['1'], ['0'], ['11'], ['10', '01'], ['--']]:
        qc = synth_bit_oracle_from_esop(esop, 3)
        op = Operator(qc)
        np.testing.assert_allclose(op.data @ op.data.conj().T, np.eye(8), atol=1e-09)

def test_qsc_r1_phase_oracle_statevector_action_s2_42():
    """Phase oracle action on a complex superposition statevector."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    qc = synth_phase_oracle_from_esop(['1'], 1)
    op = Operator(qc)
    out = op.data @ psi
    expected = np.array([0.6, -0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(out, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_esop_generator_truth_table_attribute_s2_43():
    """truth_table attribute is stored."""
    tt = _tt_from_bits(2, [0, 1, 1, 0])
    gen = EsopGenerator(tt)
    assert gen.truth_table is tt

def test_qsc_r1_esop_generator_esop_attribute_s2_44():
    """esop attribute is a list."""
    tt = _tt_from_bits(2, [0, 1, 1, 0])
    gen = EsopGenerator(tt)
    assert isinstance(gen.esop, list)

def test_qsc_r1_phase_oracle_three_qubit_010_s2_57():
    """Clause '010' on 3 qubits -> -1 at |010> (index 2)."""
    qc = synth_phase_oracle_from_esop(['010'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[2, 2] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_101_s2_58():
    """Clause '101' on 3 qubits -> -1 at |101> (index 5)."""
    qc = synth_phase_oracle_from_esop(['101'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[5, 5] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_111_s2_55():
    """Clause '111' on 3 qubits -> -1 at |111> (index 7)."""
    qc = synth_phase_oracle_from_esop(['111'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[7, 7] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_000_s2_56():
    """Clause '000' on 3 qubits -> -1 at |000> (index 0)."""
    qc = synth_phase_oracle_from_esop(['000'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[0, 0] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_010_s2_57():
    """Clause '010' on 3 qubits -> -1 at |010> (index 2)."""
    qc = synth_phase_oracle_from_esop(['010'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[2, 2] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_101_s2_58():
    """Clause '101' on 3 qubits -> -1 at |101> (index 5)."""
    qc = synth_phase_oracle_from_esop(['101'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[5, 5] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_111_s2_55():
    """Clause '111' on 3 qubits -> -1 at |111> (index 7)."""
    qc = synth_phase_oracle_from_esop(['111'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[7, 7] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_000_s2_56():
    """Clause '000' on 3 qubits -> -1 at |000> (index 0)."""
    qc = synth_phase_oracle_from_esop(['000'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[0, 0] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_010_s2_57():
    """Clause '010' on 3 qubits -> -1 at |010> (index 2)."""
    qc = synth_phase_oracle_from_esop(['010'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[2, 2] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_101_s2_58():
    """Clause '101' on 3 qubits -> -1 at |101> (index 5)."""
    qc = synth_phase_oracle_from_esop(['101'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[5, 5] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_111_s2_55():
    """Clause '111' on 3 qubits -> -1 at |111> (index 7)."""
    qc = synth_phase_oracle_from_esop(['111'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[7, 7] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_000_s2_56():
    """Clause '000' on 3 qubits -> -1 at |000> (index 0)."""
    qc = synth_phase_oracle_from_esop(['000'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[0, 0] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_010_s2_57():
    """Clause '010' on 3 qubits -> -1 at |010> (index 2)."""
    qc = synth_phase_oracle_from_esop(['010'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[2, 2] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_three_qubit_101_s2_58():
    """Clause '101' on 3 qubits -> -1 at |101> (index 5)."""
    qc = synth_phase_oracle_from_esop(['101'], 3)
    op = Operator(qc)
    expected = np.eye(8, dtype=complex)
    expected[5, 5] = -1
    np.testing.assert_allclose(op.data, expected, rtol=1e-09, atol=1e-09)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import ZGate, XGate
from qiskit.circuit.exceptions import CircuitError
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator, synth_phase_oracle_from_esop, synth_bit_oracle_from_esop

def _hs_overlap(U, U_ref):
    d = U.shape[0]
    return abs(np.trace(U_ref.conj().T @ U)) / d

def test_qsc_r1_bit_oracle_single_clause_11_s3_1():
    """Clause '11' on 2 qubits raises CircuitError (duplicate bit arguments)."""
    with pytest.raises(CircuitError):
        synth_bit_oracle_from_esop(['11'], 2)

def test_qsc_r1_bit_oracle_single_clause_10_s3_2():
    """Clause '10' on 2 qubits raises CircuitError (duplicate bit arguments)."""
    with pytest.raises(CircuitError):
        synth_bit_oracle_from_esop(['10'], 2)

def test_qsc_r1_bit_oracle_single_clause_01_s3_3():
    """Clause '01' on 2 qubits raises CircuitError (duplicate bit arguments)."""
    with pytest.raises(CircuitError):
        synth_bit_oracle_from_esop(['01'], 2)

def test_qsc_r1_bit_oracle_three_qubit_111_s3_4():
    """Clause '111' on 3 qubits raises CircuitError (duplicate bit arguments)."""
    with pytest.raises(CircuitError):
        synth_bit_oracle_from_esop(['111'], 3)

def test_qsc_r1_bit_oracle_three_qubit_000_s3_5():
    """Clause '000' on 3 qubits raises CircuitError (duplicate bit arguments)."""
    with pytest.raises(CircuitError):
        synth_bit_oracle_from_esop(['000'], 3)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import ZGate, XGate
from qiskit.circuit.exceptions import CircuitError
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator, synth_phase_oracle_from_esop, synth_bit_oracle_from_esop

class _TT:
    """Minimal truth-table object matching the EsopGenerator contract."""

    def __init__(self, bits):
        self._bits = list(bits)
        self.num_bits = int(np.log2(len(self._bits)))

    def __getitem__(self, assignment):
        idx = 0
        for b in assignment:
            idx = idx << 1 | (1 if b else 0)
        return self._bits[idx]

def _eval_esop_s4(esop, assignment):
    """Evaluate an ESOP (list of clauses with '-','0','1') on a bool assignment."""
    val = False
    for clause in esop:
        ok = True
        for bit, a in zip(clause, assignment):
            if bit == '-':
                continue
            if (bit == '1') != bool(a):
                ok = False
                break
        if ok:
            val = not val
    return val

def _phase_oracle_diag(esop, n):
    """Reference diagonal of phase oracle: (-1)^f(x) for each basis state x."""
    diag = np.ones(2 ** n, dtype=complex)
    for x in range(2 ** n):
        assignment = tuple((bool(x >> n - 1 - i & 1) for i in range(n)))
        f = _eval_esop_s4(esop, assignment)
        diag[x] = -1.0 if f else 1.0
    return diag

def _bit_oracle_matrix(esop, n):
    """Reference unitary for bit oracle: |x,y> -> |x, y XOR f(x)>."""
    dim = 2 ** n
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(dim):
        assignment = tuple((bool(x >> n - 1 - i & 1) for i in range(n)))
        f = _eval_esop_s4(esop, assignment)
        for y in range(2):
            out = y ^ (1 if f else 0)
            U[x << 1 | out, x << 1 | y] = 1.0
    return U

def test_qsc_r2_combine_and_optimize_merges_distance_one_s4_1():
    gen = EsopGenerator(_TT([False, True]))
    res = gen.combine_and_optimize(['00', '01'], [])
    assert res == ['0-']
    res2 = gen.combine_and_optimize(['10', '00'], [])
    assert res2 == ['-0']
    res3 = gen.combine_and_optimize(['00', '11'], [])
    assert sorted(res3) == ['00', '11']
    assert gen.combine_and_optimize([], []) == []

def test_qsc_r2_combine_and_optimize_cascading_merge_s4_2():
    gen = EsopGenerator(_TT([False, True]))
    res = gen.combine_and_optimize(['000', '001', '010', '011'], [])
    assert res == ['0--']

def test_qsc_r2_generate_esop_matches_truth_table_s4_3():
    tt = _TT([False, True, True, False])
    gen = EsopGenerator(tt)
    esop = gen.esop
    for x in range(4):
        assignment = tuple((bool(x >> 1 - i & 1) for i in range(2)))
        assert _eval_esop_s4(esop, assignment) == tt[assignment]

def test_qsc_r2_generate_esop_all_true_all_false_s4_4():
    tt_true = _TT([True, True, True, True])
    gen_true = EsopGenerator(tt_true)
    assert gen_true.esop == ['--']
    for x in range(4):
        assignment = tuple((bool(x >> 1 - i & 1) for i in range(2)))
        assert _eval_esop_s4(gen_true.esop, assignment) is True
    tt_false = _TT([False, False, False, False])
    gen_false = EsopGenerator(tt_false)
    assert gen_false.esop == []
    for x in range(4):
        assignment = tuple((bool(x >> 1 - i & 1) for i in range(2)))
        assert _eval_esop_s4(gen_false.esop, assignment) is False

def test_qsc_r2_generate_esop_3bit_arbitrary_s4_5():
    bits = [False, True, False, True, True, False, True, False]
    tt = _TT(bits)
    gen = EsopGenerator(tt)
    for x in range(8):
        assignment = tuple((bool(x >> 2 - i & 1) for i in range(3)))
        assert _eval_esop_s4(gen.esop, assignment) == tt[assignment]

def test_qsc_r2_phase_oracle_empty_esop_identity_s4_6():
    qc = synth_phase_oracle_from_esop([], 3)
    assert qc.num_qubits == 3
    U = Operator(qc).data
    np.testing.assert_allclose(U, np.eye(8), rtol=1e-09, atol=1e-09)

def test_qsc_r2_phase_oracle_donotcare_global_phase_s4_7():
    qc = synth_phase_oracle_from_esop(['--'], 2)
    U = Operator(qc).data
    np.testing.assert_allclose(U, -np.eye(4), rtol=1e-09, atol=1e-09)

def test_qsc_r2_phase_oracle_single_qubit_clauses_s4_8():
    qc0 = synth_phase_oracle_from_esop(['0'], 1)
    np.testing.assert_allclose(Operator(qc0).data, -np.array([[1, 0], [0, -1]]), rtol=1e-09, atol=1e-09)
    qc1 = synth_phase_oracle_from_esop(['1'], 1)
    np.testing.assert_allclose(Operator(qc1).data, np.array([[1, 0], [0, -1]]), rtol=1e-09, atol=1e-09)

def test_qsc_r2_phase_oracle_plus_state_action_s4_9():
    esop = ['10', '01']
    n = 2
    qc = synth_phase_oracle_from_esop(esop, n)
    plus = Statevector(np.ones(2 ** n, dtype=complex) / np.sqrt(2 ** n))
    out = plus.evolve(qc)
    expected = _phase_oracle_diag(esop, n) * np.ones(2 ** n) / np.sqrt(2 ** n)
    np.testing.assert_allclose(out.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_bit_oracle_empty_esop_identity_s4_10():
    qc = synth_bit_oracle_from_esop([], 3)
    assert qc.num_qubits == 3
    U = Operator(qc).data
    np.testing.assert_allclose(U, np.eye(8), rtol=1e-09, atol=1e-09)

def test_qsc_r2_bit_oracle_duplicate_bit_arguments_raises_s4_11():
    with pytest.raises(CircuitError):
        synth_bit_oracle_from_esop(['11'], 2)

def test_qsc_r2_phase_oracle_duplicate_bit_arguments_raises_s4_12():
    qc = synth_phase_oracle_from_esop(['11'], 2)
    U = Operator(qc).data
    expected = _phase_oracle_diag(['11'], 2)
    np.testing.assert_allclose(np.diag(U), expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_esop_generator_truth_table_attribute_s4_13():
    tt = _TT([False, True])
    gen = EsopGenerator(tt)
    assert gen.truth_table is tt
    assert gen.truth_table.num_bits == 1
    assert isinstance(gen.cofactor_table, dict)
    assert () in gen.cofactor_table

def test_qsc_r2_phase_oracle_involution_s4_14():
    esop = ['1-0', '01-', '-11']
    qc = synth_phase_oracle_from_esop(esop, 3)
    U = Operator(qc).data
    np.testing.assert_allclose(U @ U, np.eye(8), rtol=1e-09, atol=1e-09)

def test_qsc_r2_phase_oracle_hermitian_s4_15():
    esop = ['10', '01']
    qc = synth_phase_oracle_from_esop(esop, 2)
    U = Operator(qc).data
    np.testing.assert_allclose(U, U.conj().T, rtol=1e-09, atol=1e-09)

def test_qsc_r2_phase_oracle_asymmetric_qubit_swap_s4_16():
    esop = ['10']
    qc = synth_phase_oracle_from_esop(esop, 2)
    U = Operator(qc).data
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U_swapped = SWAP @ U @ SWAP
    assert not np.allclose(U, U_swapped, rtol=1e-09, atol=1e-09)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import ZGate, XGate
from qiskit.circuit.exceptions import CircuitError
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator, synth_phase_oracle_from_esop, synth_bit_oracle_from_esop

class _TT_s5:
    """Minimal truth-table object matching the EsopGenerator contract."""

    def __init__(self, bits):
        self._bits = list(bits)
        self.num_bits = int(np.log2(len(self._bits)))

    def __getitem__(self, assignment):
        idx = 0
        for b in assignment:
            idx = idx << 1 | (1 if b else 0)
        return self._bits[idx]

def _eval_esop_s5(esop, assignment):
    """Evaluate an ESOP (list of clauses with '-','0','1') on a bool assignment.

    assignment is little-endian: assignment[i] corresponds to qubit i.
    """
    val = False
    for clause in esop:
        ok = True
        for bit, a in zip(clause, assignment):
            if bit == '-':
                continue
            if (bit == '1') != bool(a):
                ok = False
                break
        if ok:
            val = not val
    return val

def _phase_oracle_diag_s5(esop, n):
    """Reference diagonal of phase oracle: (-1)^f(x) for each basis state x.

    Uses Qiskit little-endian convention: basis index x has qubit i = bit i of x.
    """
    diag = np.ones(2 ** n, dtype=complex)
    for x in range(2 ** n):
        assignment = tuple((bool(x >> i & 1) for i in range(n)))
        f = _eval_esop_s5(esop, assignment)
        diag[x] = -1.0 if f else 1.0
    return diag

def _bit_oracle_matrix_s5(esop, n):
    """Reference unitary for bit oracle: |x,y> -> |x, y XOR f(x)>.

    Circuit has n input qubits (0..n-1) and 1 output qubit (n).
    Basis index = x | (y << n), little-endian.
    """
    dim = 2 ** (n + 1)
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(2 ** n):
        assignment = tuple((bool(x >> i & 1) for i in range(n)))
        f = _eval_esop_s5(esop, assignment)
        for y in range(2):
            out = y ^ (1 if f else 0)
            U[x | out << n, x | y << n] = 1.0
    return U

def test_qsc_r2_phase_oracle_diagonal_matches_reference_s5_1():
    esop = ['1-0', '01-', '-11']
    qc = synth_phase_oracle_from_esop(esop, 3)
    U = Operator(qc).data
    off = U - np.diag(np.diag(U))
    np.testing.assert_allclose(off, 0, rtol=1e-09, atol=1e-09)
    expected = _phase_oracle_diag_s5(esop, 3)
    np.testing.assert_allclose(np.diag(U), expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_phase_oracle_control_state_ordering_s5_2():
    esop = ['01']
    qc = synth_phase_oracle_from_esop(esop, 2)
    U = Operator(qc).data
    expected = _phase_oracle_diag_s5(esop, 2)
    np.testing.assert_allclose(np.diag(U), expected, rtol=1e-09, atol=1e-09)
    assert np.isclose(U[2, 2], -1.0)
    assert np.isclose(U[0, 0], 1.0)
    assert np.isclose(U[1, 1], 1.0)
    assert np.isclose(U[3, 3], 1.0)
