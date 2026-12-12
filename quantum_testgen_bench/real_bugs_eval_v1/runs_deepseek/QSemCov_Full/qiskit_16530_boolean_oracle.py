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

class TruthTable:
    """Minimal truth-table object matching the EsopGenerator contract."""

    def __init__(self, values):
        if isinstance(values, dict):
            self._map = dict(values)
            self.num_bits = len(next(iter(values)))
        else:
            self._map = {}
            n = int(np.log2(len(values)))
            self.num_bits = n
            for i, v in enumerate(values):
                bits = tuple((bool(i >> n - 1 - k & 1) for k in range(n)))
                self._map[bits] = bool(v)

    def __getitem__(self, key):
        return self._map[tuple(key)]

def _phase_oracle_reference(esop, num_qubits):
    dim = 2 ** num_qubits
    diag = np.ones(dim, dtype=complex)
    for x in range(dim):
        bits = [x >> num_qubits - 1 - k & 1 for k in range(num_qubits)]
        f = 0
        for clause in esop:
            match = True
            for i, c in enumerate(clause):
                if c == '-':
                    continue
                if int(c) != bits[i]:
                    match = False
                    break
            if match:
                f ^= 1
        diag[x] = (-1) ** f
    return np.diag(diag)

def _bit_oracle_reference(esop, num_qubits):
    dim = 2 ** num_qubits
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(dim):
        bits = [x >> num_qubits - 1 - k & 1 for k in range(num_qubits)]
        f = 0
        for clause in esop:
            match = True
            for i, c in enumerate(clause):
                if c == '-':
                    continue
                if int(c) != bits[i]:
                    match = False
                    break
            if match:
                f ^= 1
        y = bits[-1]
        out = y ^ f
        new_bits = bits[:-1] + [out]
        y_new = 0
        for b in new_bits:
            y_new = y_new << 1 | b
        U[y_new, x] = 1.0
    return U

def test_qsc_r1_clause_diff_exact_indices_s2_1():
    tt = TruthTable([0, 1, 1, 0])
    gen = EsopGenerator(tt)
    assert gen.clause_diff('01', '01') == []
    assert gen.clause_diff('01', '11') == [0]
    assert gen.clause_diff('01', '00') == [1]
    assert gen.clause_diff('01', '10') == [0, 1]
    assert gen.clause_diff('--0', '0-0') == [0]
    assert gen.clause_diff('--0', '---') == [2]

def test_qsc_r1_clause_diff_three_bit_exact_s2_2():
    tt = TruthTable([0] * 8)
    gen = EsopGenerator(tt)
    assert gen.clause_diff('010', '011') == [2]
    assert gen.clause_diff('010', '110') == [0]
    assert gen.clause_diff('010', '000') == [1]
    assert gen.clause_diff('010', '101') == [0, 1, 2]

def test_qsc_r1_combine_and_optimize_merges_distance_one_s2_3():
    tt = TruthTable([0, 1, 1, 0])
    gen = EsopGenerator(tt)
    assert gen.combine_and_optimize(['00'], ['01']) == ['0-']
    assert gen.combine_and_optimize(['10'], ['11']) == ['1-']
    assert gen.combine_and_optimize(['00'], ['10']) == ['-0']

def test_qsc_r1_combine_and_optimize_no_merge_when_distance_two_s2_4():
    tt = TruthTable([0, 1, 1, 0])
    gen = EsopGenerator(tt)
    res = gen.combine_and_optimize(['00'], ['11'])
    assert sorted(res) == sorted(['00', '11'])

def test_qsc_r1_combine_and_optimize_iterated_merging_s2_5():
    tt = TruthTable([0] * 8)
    gen = EsopGenerator(tt)
    res = gen.combine_and_optimize(['000', '001', '010', '011'], [])
    assert res == ['0--']

def test_qsc_r1_combine_and_optimize_empty_inputs_s2_6():
    tt = TruthTable([0, 1, 1, 0])
    gen = EsopGenerator(tt)
    assert gen.combine_and_optimize([], []) == []

def test_qsc_r1_combine_and_optimize_duplicate_clause_not_added_s2_7():
    tt = TruthTable([0, 1, 1, 0])
    gen = EsopGenerator(tt)
    res = gen.combine_and_optimize(['0-', '00'], ['01'])
    assert '0-' in res

def test_qsc_r1_generate_esop_all_false_s2_8():
    tt = TruthTable([0, 0, 0, 0])
    gen = EsopGenerator(tt)
    assert gen.esop == []

def test_qsc_r1_generate_esop_all_true_s2_9():
    tt = TruthTable([1, 1, 1, 1])
    gen = EsopGenerator(tt)
    assert gen.esop == ['--']

def test_qsc_r1_generate_esop_single_minterm_s2_10():
    tt = TruthTable([0, 1, 0, 0])
    gen = EsopGenerator(tt)
    ref = _phase_oracle_reference(gen.esop, 2)
    expected = np.diag([1, -1, 1, 1]).astype(complex)
    np.testing.assert_allclose(ref, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_generate_esop_parity_function_s2_11():
    tt = TruthTable([0, 1, 1, 0])
    gen = EsopGenerator(tt)
    ref = _phase_oracle_reference(gen.esop, 2)
    expected = np.diag([1, -1, -1, 1]).astype(complex)
    np.testing.assert_allclose(ref, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_generate_esop_three_bit_function_s2_12():
    vals = [0, 1, 0, 1, 0, 1, 0, 1]
    tt = TruthTable(vals)
    gen = EsopGenerator(tt)
    ref = _phase_oracle_reference(gen.esop, 3)
    expected = np.diag([(-1) ** v for v in vals]).astype(complex)
    np.testing.assert_allclose(ref, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_generate_esop_cofactor_table_populated_s2_13():
    tt = TruthTable([0, 1, 1, 0])
    gen = EsopGenerator(tt)
    assert len(gen.cofactor_table) > 0
    assert () in gen.cofactor_table
    assert gen.cofactor_table[()] == gen.esop

def test_qsc_r1_phase_oracle_esop_equivalence_under_merging_s2_14():
    esop_a = ['01', '10']
    esop_b = ['-1', '1-']
    Ua = Operator(synth_phase_oracle_from_esop(esop_a, 2)).data
    Ub = Operator(synth_phase_oracle_from_esop(esop_b, 2)).data
    np.testing.assert_allclose(Ua, Ub, rtol=1e-09, atol=1e-09)

def test_qsc_r1_generator_three_bit_random_function_s2_15():
    rng = np.random.default_rng(42)
    vals = rng.integers(0, 2, size=8).tolist()
    tt = TruthTable(vals)
    gen = EsopGenerator(tt)
    ref = _phase_oracle_reference(gen.esop, 3)
    expected = np.diag([(-1) ** v for v in vals]).astype(complex)
    np.testing.assert_allclose(ref, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_generator_four_bit_function_s2_16():
    vals = [1 if i % 2 == 0 else 0 for i in range(16)]
    tt = TruthTable(vals)
    gen = EsopGenerator(tt)
    ref = _phase_oracle_reference(gen.esop, 4)
    expected = np.diag([(-1) ** v for v in vals]).astype(complex)
    np.testing.assert_allclose(ref, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_returns_quantum_circuit_s2_17():
    qc = synth_phase_oracle_from_esop(['11'], 2)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    assert qc.num_clbits == 0

def test_qsc_r1_bit_oracle_returns_quantum_circuit_s2_18():
    qc = synth_bit_oracle_from_esop(['11'], 3)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    assert qc.num_clbits == 0

def test_qsc_r1_phase_oracle_esop_equivalence_under_merging_three_bit_s2_19():
    esop_a = ['000', '001', '010', '011']
    esop_b = ['0--']
    Ua = Operator(synth_phase_oracle_from_esop(esop_a, 3)).data
    Ub = Operator(synth_phase_oracle_from_esop(esop_b, 3)).data
    np.testing.assert_allclose(Ua, Ub, rtol=1e-09, atol=1e-09)

def test_qsc_r1_bit_oracle_esop_equivalence_under_merging_three_bit_s2_20():
    esop_a = ['000', '001', '010', '011']
    esop_b = ['0--']
    Ua = Operator(synth_bit_oracle_from_esop(esop_a, 4)).data
    Ub = Operator(synth_bit_oracle_from_esop(esop_b, 4)).data
    np.testing.assert_allclose(Ua, Ub, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_unitary_property_s2_21():
    esop = ['1-0', '01-', '-11']
    U = Operator(synth_phase_oracle_from_esop(esop, 3)).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(8), rtol=1e-09, atol=1e-09)

def test_qsc_r1_bit_oracle_unitary_property_s2_22():
    esop = ['1-0', '01-', '-11']
    U = Operator(synth_bit_oracle_from_esop(esop, 4)).data
    np.testing.assert_allclose(U @ U.conj().T, np.eye(16), rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_esop_equivalence_under_merging_four_bit_s2_23():
    esop_a = [format(i, '04b') for i in range(8)]
    esop_b = ['0---']
    Ua = Operator(synth_phase_oracle_from_esop(esop_a, 4)).data
    Ub = Operator(synth_phase_oracle_from_esop(esop_b, 4)).data
    np.testing.assert_allclose(Ua, Ub, rtol=1e-09, atol=1e-09)

def test_qsc_r1_bit_oracle_esop_equivalence_under_merging_four_bit_s2_24():
    esop_a = [format(i, '04b') for i in range(8)]
    esop_b = ['0---']
    Ua = Operator(synth_bit_oracle_from_esop(esop_a, 5)).data
    Ub = Operator(synth_bit_oracle_from_esop(esop_b, 5)).data
    np.testing.assert_allclose(Ua, Ub, rtol=1e-09, atol=1e-09)

def test_qsc_r1_phase_oracle_esop_equivalence_under_merging_five_bit_s2_25():
    esop_a = [format(i, '05b') for i in range(16)]
    esop_b = ['0----']
    Ua = Operator(synth_phase_oracle_from_esop(esop_a, 5)).data
    Ub = Operator(synth_phase_oracle_from_esop(esop_b, 5)).data
    np.testing.assert_allclose(Ua, Ub, rtol=1e-09, atol=1e-09)

def test_qsc_r1_bit_oracle_esop_equivalence_under_merging_five_bit_s2_26():
    esop_a = [format(i, '05b') for i in range(16)]
    esop_b = ['0----']
    Ua = Operator(synth_bit_oracle_from_esop(esop_a, 6)).data
    Ub = Operator(synth_bit_oracle_from_esop(esop_b, 6)).data
    np.testing.assert_allclose(Ua, Ub, rtol=1e-09, atol=1e-09)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import ZGate, XGate
from qiskit.circuit.exceptions import CircuitError
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator, synth_phase_oracle_from_esop, synth_bit_oracle_from_esop

class _TruthTable_s3:
    """Minimal truth-table object matching the documented contract."""

    def __init__(self, values):
        self.values = list(values)
        self.num_bits = int(np.log2(len(self.values)))

    def __getitem__(self, assignment):
        idx = 0
        for bit in assignment:
            idx = idx << 1 | int(bool(bit))
        return self.values[idx]

def _eval_esop_s3(esop, assignment):
    """Evaluate an ESOP (XOR of product clauses) on a boolean assignment."""
    result = False
    for clause in esop:
        clause_val = True
        for bit, ch in zip(assignment, clause):
            if ch == '-':
                continue
            if int(ch) != int(bool(bit)):
                clause_val = False
                break
        result ^= clause_val
    return result

def _phase_oracle_reference_s3(esop, num_qubits):
    """Reference: diagonal unitary diag((-1)^{f(x)}) over all x."""
    dim = 2 ** num_qubits
    diag = np.ones(dim, dtype=complex)
    for x in range(dim):
        assignment = tuple((x >> num_qubits - 1 - i & 1 for i in range(num_qubits)))
        f = _eval_esop_s3(esop, assignment)
        diag[x] = -1.0 if f else 1.0
    return np.diag(diag)

def _bit_oracle_reference_s3(esop, num_qubits):
    """Reference: |x>|y> -> |x>|y XOR f(x)>; last qubit is output."""
    dim = 2 ** num_qubits
    out = np.zeros((dim, dim), dtype=complex)
    n_in = num_qubits - 1
    for x in range(2 ** n_in):
        assignment = tuple((x >> n_in - 1 - i & 1 for i in range(n_in)))
        f = int(_eval_esop_s3(esop, assignment))
        for y in (0, 1):
            src = x << 1 | y
            dst = x << 1 | y ^ f
            out[dst, src] = 1.0
    return out

def test_qsc_r2_esop_reconstructs_truth_table_exhaustively_s3_1():
    tt = _TruthTable_s3([0, 1, 1, 0])
    gen = EsopGenerator(tt)
    for a in (False, True):
        for b in (False, True):
            assert _eval_esop_s3(gen.esop, (a, b)) == bool(tt[a, b])

def test_qsc_r2_esop_reconstructs_3bit_majority_s3_2():
    vals = []
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                vals.append(1 if a + b + c >= 2 else 0)
    tt = _TruthTable_s3(vals)
    gen = EsopGenerator(tt)
    for a in (False, True):
        for b in (False, True):
            for c in (False, True):
                assert _eval_esop_s3(gen.esop, (a, b, c)) == bool(tt[a, b, c])

def test_qsc_r2_esop_all_false_and_all_true_s3_3():
    tt_false = _TruthTable_s3([0, 0, 0, 0])
    gen_false = EsopGenerator(tt_false)
    assert gen_false.esop == []
    for a in (False, True):
        for b in (False, True):
            assert _eval_esop_s3(gen_false.esop, (a, b)) is False
    tt_true = _TruthTable_s3([1, 1, 1, 1])
    gen_true = EsopGenerator(tt_true)
    assert gen_true.esop == ['--']
    for a in (False, True):
        for b in (False, True):
            assert _eval_esop_s3(gen_true.esop, (a, b)) is True

def test_qsc_r2_esop_single_bit_identity_s3_4():
    tt = _TruthTable_s3([0, 1])
    gen = EsopGenerator(tt)
    assert _eval_esop_s3(gen.esop, (False,)) is False
    assert _eval_esop_s3(gen.esop, (True,)) is True

def test_qsc_r2_esop_cofactor_table_populated_s3_5():
    tt = _TruthTable_s3([0, 1, 1, 0])
    gen = EsopGenerator(tt)
    assert () in gen.cofactor_table
    assert (False,) in gen.cofactor_table
    assert (True,) in gen.cofactor_table
    assert gen.cofactor_table[()] == gen.esop

def test_qsc_r2_clause_diff_exact_indices_s3_6():
    gen = EsopGenerator(_TruthTable_s3([0, 1]))
    assert gen.clause_diff('--0', '---') == [2]
    assert gen.clause_diff('0-1', '1-1') == [0]
    assert gen.clause_diff('000', '111') == [0, 1, 2]
    assert gen.clause_diff('010', '010') == []

def test_qsc_r2_combine_and_optimize_merges_distance_one_s3_7():
    gen = EsopGenerator(_TruthTable_s3([0, 1]))
    out = gen.combine_and_optimize(['00'], ['01'])
    assert out == ['0-']
    out2 = gen.combine_and_optimize(['10'], ['11'])
    assert out2 == ['1-']

def test_qsc_r2_combine_and_optimize_no_merge_when_distance_two_s3_8():
    gen = EsopGenerator(_TruthTable_s3([0, 1]))
    out = gen.combine_and_optimize(['00'], ['11'])
    assert sorted(out) == sorted(['00', '11'])

def test_qsc_r2_combine_and_optimize_empty_inputs_s3_9():
    gen = EsopGenerator(_TruthTable_s3([0, 1]))
    assert gen.combine_and_optimize([], []) == []

def test_qsc_r2_bit_oracle_duplicate_bit_arguments_raises_s3_10():
    with pytest.raises(CircuitError):
        synth_bit_oracle_from_esop(['1-0', '01-', '-11'], 3)

def test_qsc_r2_phase_oracle_zero_qubits_empty_esop_s3_11():
    qc = synth_phase_oracle_from_esop([], 0)
    assert qc.num_qubits == 0

def test_qsc_r2_bit_oracle_zero_qubits_empty_esop_s3_12():
    qc = synth_bit_oracle_from_esop([], 0)
    assert qc.num_qubits == 0

def test_qsc_r2_esop_generate_esop_empty_assignment_returns_list_s3_13():
    tt = _TruthTable_s3([0, 1, 1, 0])
    gen = EsopGenerator(tt)
    result = gen.generate_esop(())
    assert isinstance(result, list)
    assert result == gen.esop

def test_qsc_r2_esop_combine_and_optimize_returns_list_s3_14():
    gen = EsopGenerator(_TruthTable_s3([0, 1]))
    result = gen.combine_and_optimize([], [])
    assert isinstance(result, list)
    assert result == []

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import ZGate, XGate
from qiskit.circuit.exceptions import CircuitError
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator, synth_phase_oracle_from_esop, synth_bit_oracle_from_esop

def _eval_esop_s4(esop, assignment):
    """Evaluate an ESOP on a boolean assignment.

    Clauses are right-aligned to the assignment (matching the synthesis
    convention where the output qubit is q0 and inputs are q1..q_{n-1}).
    """
    result = False
    n = len(assignment)
    for clause in esop:
        padded = '-' * (n - len(clause)) + clause
        clause_val = True
        for bit, ch in zip(assignment, padded):
            if ch == '-':
                continue
            if int(ch) != int(bool(bit)):
                clause_val = False
                break
        result ^= clause_val
    return result

def _bit_oracle_reference_s4(esop, num_qubits):
    """Reference bit oracle: |q0, x> -> |q0 XOR f(x), x>.

    Output qubit is q0; input qubits are q1..q_{n-1}.  The statevector
    index is q0 * 2^{n-1} + x.
    """
    dim = 2 ** num_qubits
    out = np.zeros((dim, dim), dtype=complex)
    n_in = num_qubits - 1
    for x in range(2 ** n_in):
        assignment = tuple((x >> n_in - 1 - i & 1 for i in range(n_in)))
        f = int(_eval_esop_s4(esop, assignment))
        for y in (0, 1):
            src = y << n_in | x
            dst = (y ^ f) << n_in | x
            out[dst, src] = 1.0
    return out

def test_qsc_r2_bit_oracle_duplicate_output_control_raises_s4_1():
    with pytest.raises(CircuitError):
        synth_bit_oracle_from_esop(['10', '01'], 2)
    with pytest.raises(CircuitError):
        synth_bit_oracle_from_esop(['11-', '1-1', '-11'], 3)
