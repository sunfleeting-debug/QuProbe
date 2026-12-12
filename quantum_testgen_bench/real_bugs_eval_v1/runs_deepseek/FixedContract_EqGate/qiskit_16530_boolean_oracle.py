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

class _TT:
    """Minimal truth-table stub matching the documented contract used by EsopGenerator."""

    def __init__(self, num_bits, values):
        self.num_bits = num_bits
        self._values = dict(values)

    def __getitem__(self, assignment):
        return self._values[tuple(assignment)]

def _phase_oracle_diag(esop, num_qubits):
    """First-principles reference: diagonal of the phase oracle in the computational basis."""
    dim = 1 << num_qubits
    diag = np.ones(dim, dtype=complex)
    for x in range(dim):
        bits = [x >> num_qubits - 1 - i & 1 for i in range(num_qubits)]
        parity = 0
        for clause in esop:
            match = True
            for i, c in enumerate(clause):
                if c == '-':
                    continue
                if int(c) != bits[i]:
                    match = False
                    break
            if match:
                parity ^= 1
        if parity:
            diag[x] = -1.0
    return diag

def _bit_oracle_action(esop, num_qubits):
    """First-principles reference: bit oracle maps |x>|y> -> |x>|y xor f(x)>."""
    n_in = num_qubits - 1
    dim_in = 1 << n_in
    dim = 1 << num_qubits
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(dim_in):
        bits = [x >> n_in - 1 - i & 1 for i in range(n_in)]
        parity = 0
        for clause in esop:
            match = True
            for i, c in enumerate(clause):
                if c == '-':
                    continue
                if int(c) != bits[i]:
                    match = False
                    break
            if match:
                parity ^= 1
        for y in (0, 1):
            src = x << 1 | y
            dst = x << 1 | y ^ parity
            U[dst, src] = 1.0
    return U

def test_fceg_r1_esop_truth_table_constant_true_s2_1():
    """[I1]/[O1] Constant-true function -> single all-don't-care clause."""
    tt = _TT(2, {(False, False): True, (False, True): True, (True, False): True, (True, True): True})
    gen = EsopGenerator(tt)
    assert gen.esop == ['--']
    assert gen.combine_and_optimize([], []) == []

def test_fceg_r1_esop_truth_table_constant_false_s2_2():
    """[I1]/[O1] Constant-false function -> empty ESOP."""
    tt = _TT(2, {(False, False): False, (False, True): False, (True, False): False, (True, True): False})
    gen = EsopGenerator(tt)
    assert gen.esop == []

def test_fceg_r1_esop_single_minterm_s2_3():
    """[I1]/[O1] Single minterm -> exactly one fully-specified clause."""
    tt = _TT(2, {(False, False): False, (False, True): False, (True, False): True, (True, True): False})
    gen = EsopGenerator(tt)
    assert gen.esop == ['10']

def test_fceg_r1_clause_diff_and_combine_s2_4():
    """[O1] clause_diff indices and combine_and_optimize distance-1 merge."""
    tt = _TT(1, {(False,): False, (True,): True})
    gen = EsopGenerator(tt)
    assert gen.clause_diff('--0', '0-0') == [0]
    assert gen.clause_diff('000', '111') == [0, 1, 2]
    assert gen.clause_diff('010', '010') == []
    merged = gen.combine_and_optimize(['00'], ['01'])
    assert merged == ['0-']

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import ZGate, XGate
from qiskit.circuit.exceptions import CircuitError
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator, synth_phase_oracle_from_esop, synth_bit_oracle_from_esop

def _phase_oracle_diag_s3(esop, num_qubits):
    """Reference phase-oracle diagonal using the module's LSB-first bit convention.

    Clause character index ``i`` corresponds to qubit ``i`` (bit ``i`` of the
    integer basis-state index).
    """
    dim = 1 << num_qubits
    diag = np.ones(dim, dtype=complex)
    for x in range(dim):
        bits = [x >> i & 1 for i in range(num_qubits)]
        parity = 0
        for clause in esop:
            match = True
            for i, c in enumerate(clause):
                if c == '-':
                    continue
                if int(c) != bits[i]:
                    match = False
                    break
            if match:
                parity ^= 1
        if parity:
            diag[x] = -1.0
    return diag

def _bit_oracle_action_s3(esop, num_qubits):
    """Reference bit-oracle permutation using the module's LSB-first convention.

    The output qubit is qubit 0 (LSB); input qubits are 1..num_qubits-1.
    Clause character index ``i`` corresponds to input qubit ``i+1``.
    """
    n_in = num_qubits - 1
    dim = 1 << num_qubits
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(dim):
        in_bits = [x >> i + 1 & 1 for i in range(n_in)]
        parity = 0
        for clause in esop:
            match = True
            for i, c in enumerate(clause):
                if c == '-':
                    continue
                if int(c) != in_bits[i]:
                    match = False
                    break
            if match:
                parity ^= 1
        y = x & 1
        dst = x & ~1 | y ^ parity
        U[dst, x] = 1.0
    return U

def _assert_phase_oracle_matches(U, esop, n):
    """Gauge-invariant check: diagonal phase oracle matching reference up to global phase."""
    ref = _phase_oracle_diag_s3(esop, n)
    diag = np.diag(U)
    off = U - np.diag(diag)
    np.testing.assert_allclose(off, np.zeros_like(off), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(diag / diag[0], ref / ref[0], rtol=1e-09, atol=1e-09)

def test_fceg_r1_phase_oracle_diagonal_matches_reference_s3_1():
    """[I1]/[O1] Phase oracle diagonal equals (-1)^f(x) from first principles."""
    esop = ['10', '01']
    n = 3
    qc = synth_phase_oracle_from_esop(esop, n)
    assert qc.num_qubits == n
    U = Operator(qc).data
    _assert_phase_oracle_matches(U, esop, n)

def test_fceg_r1_phase_oracle_global_phase_clause_s3_2():
    """[O1] All-don't-care clause contributes a uniform (global) phase."""
    esop = ['--']
    n = 2
    qc = synth_phase_oracle_from_esop(esop, n)
    U = Operator(qc).data
    diag = np.diag(U)
    off = U - np.diag(diag)
    np.testing.assert_allclose(off, np.zeros_like(off), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(diag, diag[0] * np.ones_like(diag), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(np.abs(diag), np.ones_like(np.abs(diag)), rtol=1e-09, atol=1e-09)

def test_fceg_r1_phase_oracle_involution_and_adjoint_s3_3():
    """[O3] Phase oracle is its own inverse (diagonal +-1) and Hermitian up to global phase."""
    esop = ['1-0', '01-']
    n = 3
    qc = synth_phase_oracle_from_esop(esop, n)
    U = Operator(qc).data
    _assert_phase_oracle_matches(U, esop, n)
    d = np.diag(U)
    np.testing.assert_allclose(np.abs(d), np.ones_like(np.abs(d)), rtol=1e-09, atol=1e-09)
    UU = U @ U
    dUU = np.diag(UU)
    offUU = UU - np.diag(dUU)
    np.testing.assert_allclose(offUU, np.zeros_like(offUU), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(dUU, dUU[0] * np.ones_like(dUU), rtol=1e-09, atol=1e-09)
    UUh = U @ U.conj().T
    dUUh = np.diag(UUh)
    offUUh = UUh - np.diag(dUUh)
    np.testing.assert_allclose(offUUh, np.zeros_like(offUUh), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(dUUh, dUUh[0] * np.ones_like(dUUh), rtol=1e-09, atol=1e-09)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector
from qiskit.circuit import CircuitError
from qiskit.synthesis.boolean.boolean_expression_synth import EsopGenerator, synth_phase_oracle_from_esop, synth_bit_oracle_from_esop

class _TT_s4:
    """Minimal truth-table stub matching the EsopGenerator contract."""

    def __init__(self, bits):
        self.bits = tuple((bool(b) for b in bits))
        self.num_bits = len(self.bits)

    def __getitem__(self, assignment):
        idx = 0
        for b in assignment:
            idx = idx << 1 | int(bool(b))
        return self.bits[idx]

def _phase_oracle_diag_s4(esop, n):
    """Reference: phase oracle diagonal = (-1)^{f(x)} for x in 0..2^n-1."""
    diag = np.ones(2 ** n, dtype=complex)
    for x in range(2 ** n):
        bits = [x >> n - 1 - i & 1 for i in range(n)]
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
        diag[x] = -1.0 if f else 1.0
    return diag

def _bit_oracle_action_s4(esop, n):
    """Reference: bit oracle maps |x>|y> -> |x>|y xor f(x)>."""
    dim = 2 ** n
    U = np.zeros((dim, dim), dtype=complex)
    for x in range(dim):
        bits = [x >> n - 1 - i & 1 for i in range(n)]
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
        new_y = y ^ f
        new_bits = bits[:-1] + [new_y]
        xp = 0
        for b in new_bits:
            xp = xp << 1 | b
        U[xp, x] = 1.0
    return U

def test_fceg_r2_bit_oracle_duplicate_bit_arguments_raises_s4_1():
    with pytest.raises(CircuitError):
        synth_bit_oracle_from_esop(['1-0', '01-'], 3)
