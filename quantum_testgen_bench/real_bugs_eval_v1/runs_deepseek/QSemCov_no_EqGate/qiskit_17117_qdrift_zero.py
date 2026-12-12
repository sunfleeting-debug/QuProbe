# === Segment 0 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.evolution.qdrift import QDrift

def _make_evolution(pauli_list, time, num_qubits=None):
    op = SparsePauliOp.from_sparse_list(pauli_list, num_qubits=num_qubits)
    return PauliEvolutionGate(op, time=time)

def test_qdrift_seed_determinism_s0_1():
    paulis = [('X', [0], 1.0), ('Y', [1], 2.0), ('Z', [0, 1], 0.5)]
    ev = _make_evolution(paulis, time=1.0, num_qubits=2)
    a = QDrift(reps=2, seed=42).expand(ev)
    b = QDrift(reps=2, seed=42).expand(ev)
    assert a == b
    c = QDrift(reps=2, seed=43).expand(ev)
    assert a != c

def test_qdrift_num_gates_formula_s0_2():
    paulis = [('X', [0], 1.0), ('Y', [1], 2.0), ('Z', [0, 1], 0.5)]
    lambd = 1.0 + 2.0 + 0.5
    time = 0.7
    reps = 3
    expected = math.ceil(2 * lambd ** 2 * time ** 2 * reps)
    ev = _make_evolution(paulis, time=time, num_qubits=2)
    res = QDrift(reps=reps, seed=5).expand(ev)
    assert len(res) == expected

def test_qdrift_rescaled_time_value_s0_3():
    paulis = [('X', [0], 1.0), ('Y', [1], 2.0)]
    lambd = 3.0
    time = 0.5
    reps = 2
    num_gates = math.ceil(2 * lambd ** 2 * time ** 2 * reps)
    rescaled = 2 * lambd / num_gates * time
    ev = _make_evolution(paulis, time=time, num_qubits=2)
    res = QDrift(reps=reps, seed=11).expand(ev)
    assert len(res) == num_gates
    for _, _, coeff in res:
        assert abs(abs(coeff) - rescaled) < 1e-12

def test_qdrift_coeff_sign_matches_pauli_sign_s0_4():
    paulis = [('X', [0], 1.0), ('Y', [1], 2.0)]
    ev = _make_evolution(paulis, time=0.5, num_qubits=2)
    res = QDrift(reps=1, seed=3).expand(ev)
    for _, _, coeff in res:
        assert coeff > 0
    paulis_neg = [('X', [0], -1.0), ('Y', [1], 2.0)]
    ev_neg = _make_evolution(paulis_neg, time=0.5, num_qubits=2)
    res_neg = QDrift(reps=1, seed=3).expand(ev_neg)
    signs = [np.sign(c) for _, _, c in res_neg]
    assert -1.0 in signs

def test_qdrift_identity_zero_time_s0_5():
    paulis = [('X', [0], 1.0), ('Y', [1], 2.0)]
    ev = _make_evolution(paulis, time=0.0, num_qubits=2)
    res = QDrift(reps=1, seed=1).expand(ev)
    assert res == []

def test_qdrift_identity_zero_coeffs_s0_6():
    paulis = [('X', [0], 0.0), ('Y', [1], 0.0)]
    ev = _make_evolution(paulis, time=1.0, num_qubits=2)
    res = QDrift(reps=1, seed=1).expand(ev)
    assert res == []

def test_qdrift_identity_empty_pauli_list_s0_7():
    op = SparsePauliOp.from_sparse_list([], num_qubits=2)
    ev = PauliEvolutionGate(op, time=1.0)
    res = QDrift(reps=1, seed=1).expand(ev)
    assert res == []

def test_qdrift_list_of_operators_s0_8():
    op1 = SparsePauliOp.from_sparse_list([('X', [0], 1.0)], num_qubits=2)
    op2 = SparsePauliOp.from_sparse_list([('Z', [1], 2.0)], num_qubits=2)
    ev = PauliEvolutionGate([op1, op2], time=0.5)
    res = QDrift(reps=1, seed=2).expand(ev)
    assert len(res) > 0
    labels = {label for label, _, _ in res}
    assert labels.issubset({'X', 'Z'})

def test_qdrift_preserve_order_false_reorders_s0_9():
    paulis = [('X', [0], 1.0), ('Y', [1], 1.0), ('Z', [0, 1], 1.0)]
    ev = _make_evolution(paulis, time=1.0, num_qubits=2)
    ordered = QDrift(reps=2, seed=9, preserve_order=True).expand(ev)
    reordered = QDrift(reps=2, seed=9, preserve_order=False).expand(ev)
    assert sorted(ordered) == sorted(reordered)

def test_qdrift_reps_scaling_s0_10():
    paulis = [('X', [0], 1.0), ('Y', [1], 1.0)]
    ev = _make_evolution(paulis, time=0.5, num_qubits=2)
    r1 = QDrift(reps=1, seed=4).expand(ev)
    r2 = QDrift(reps=2, seed=4).expand(ev)
    assert len(r2) == 2 * len(r1)

def test_qdrift_weights_proportional_sampling_s0_11():
    paulis = [('X', [0], 100.0), ('Y', [1], 0.001)]
    ev = _make_evolution(paulis, time=0.1, num_qubits=2)
    res = QDrift(reps=1, seed=6).expand(ev)
    labels = [label for label, _, _ in res]
    assert labels.count('X') > labels.count('Y')

def test_qdrift_returns_float_coeffs_s0_12():
    paulis = [('X', [0], 1.0), ('Y', [1], 2.0)]
    ev = _make_evolution(paulis, time=0.5, num_qubits=2)
    res = QDrift(reps=1, seed=8).expand(ev)
    for _, _, coeff in res:
        assert isinstance(coeff, float)
        assert np.isfinite(coeff)

def test_qdrift_approximates_exact_evolution_s0_13():
    paulis = [('X', [0], 1.0), ('Z', [0], 1.0)]
    time = 0.05
    ev = _make_evolution(paulis, time=time, num_qubits=1)
    exact = Operator(ev)
    qd = QDrift(reps=1, seed=42)
    sampled = qd.expand(ev)
    qc = QuantumCircuit(1)
    for label, qubits, coeff in sampled:
        sub = SparsePauliOp.from_sparse_list([(label, list(qubits), coeff)], num_qubits=1)
        qc.compose(PauliEvolutionGate(sub, time=1.0), inplace=True)
    approx = Operator(qc)
    fid = np.abs(np.trace(exact.data.conj().T @ approx.data)) / 2
    assert fid > 0.9

# === Segment 1 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.evolution.qdrift import QDrift

def _make_evolution_s1(pauli_list, time, num_qubits=None):
    op = SparsePauliOp.from_sparse_list(pauli_list, num_qubits=num_qubits)
    return PauliEvolutionGate(op, time=time)

def test_qdrift_expand_returns_list_of_tuples_s1_1():
    paulis = [('X', [0], 1.0), ('Z', [1], 1.0)]
    ev = _make_evolution_s1(paulis, time=0.5, num_qubits=2)
    res = QDrift(reps=1, seed=1).expand(ev)
    assert isinstance(res, list)
    for item in res:
        assert isinstance(item, tuple)
        assert len(item) == 3
        label, qubits, coeff = item
        assert isinstance(label, str)
        assert isinstance(qubits, list)
        assert isinstance(coeff, float)

def test_qdrift_single_pauli_exact_s1_2():
    paulis = [('X', [0], 2.0)]
    lambd = 2.0
    time = 0.3
    reps = 1
    num_gates = math.ceil(2 * lambd ** 2 * time ** 2 * reps)
    rescaled = 2 * lambd / num_gates * time
    ev = _make_evolution_s1(paulis, time=time, num_qubits=1)
    res = QDrift(reps=reps, seed=1).expand(ev)
    assert len(res) == num_gates
    for label, qubits, coeff in res:
        assert label == 'X'
        assert qubits == [0]
        assert abs(coeff - rescaled) < 1e-12

# === Segment 2 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.evolution.qdrift import QDrift

def _make_evolution_s2(pauli_list, time, num_qubits=None):
    op = SparsePauliOp.from_sparse_list(pauli_list, num_qubits=num_qubits)
    return PauliEvolutionGate(op, time=time)

def test_qdrift_default_attributes_s2_1():
    qd = QDrift()
    assert qd.reps == 1
    assert qd.insert_barriers is False
    assert qd.atomic_evolution is None
    assert qd.preserve_order is True
    assert qd.sampled_ops is None
    assert isinstance(qd.rng, np.random.Generator)

def test_qdrift_custom_attributes_s2_2():
    qd = QDrift(reps=3, insert_barriers=True, seed=7, preserve_order=False)
    assert qd.reps == 3
    assert qd.insert_barriers is True
    assert qd.preserve_order is False

# === Segment 3 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.evolution.qdrift import QDrift

def _make_gate(op, time=1.0):
    return PauliEvolutionGate(op, time=time)

def test_qsc_r1_expand_exact_structure_and_rescaled_time_s3_1():
    """expand() must return tuples (pauli_str, qubit_indices, rescaled_time) with
    rescaled_time = 2*lambda/num_gates*time and num_gates = ceil(2*lambda^2*t^2*reps)."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.25), ('Z', 0.25)])
    time = 0.7
    reps = 1
    qd = QDrift(reps=reps, seed=42)
    gate = _make_gate(op, time=time)
    res = qd.expand(gate)
    lambd = 0.5 + 0.25 + 0.25
    num_gates = math.ceil(2 * lambd ** 2 * time ** 2 * reps)
    assert len(res) == num_gates
    expected_time = 2 * lambd / num_gates * time
    for entry in res:
        assert isinstance(entry, tuple) and len(entry) == 3
        pstr, qidx, t = entry
        assert isinstance(pstr, str)
        assert isinstance(qidx, list)
        assert np.isclose(t, expected_time, rtol=1e-12, atol=1e-12)
        assert t > 0

def test_qsc_r1_expand_identity_returns_empty_s3_2():
    """lambda == 0 (all-zero coefficients) must return []."""
    op = SparsePauliOp.from_list([('X', 0.0), ('Z', 0.0)])
    qd = QDrift(seed=1)
    assert qd.expand(_make_gate(op, time=1.0)) == []

def test_qsc_r1_expand_zero_time_returns_empty_s3_3():
    """time == 0 must return [] regardless of coefficients."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)])
    qd = QDrift(seed=1)
    assert qd.expand(_make_gate(op, time=0.0)) == []

def test_qsc_r1_expand_list_of_operators_s3_4():
    """expand() must accept a list of SparsePauliOps and flatten them."""
    ops = [SparsePauliOp.from_list([('X', 0.5)]), SparsePauliOp.from_list([('Z', 0.5)])]
    qd = QDrift(seed=3)
    res = qd.expand(_make_gate(ops, time=1.0))
    assert len(res) > 0
    for pstr, qidx, t in res:
        assert pstr in ('X', 'Z')
        assert qidx == [0]

def test_qsc_r1_expand_reps_scaling_s3_5():
    """num_gates scales linearly with reps."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)])
    time = 1.0
    lambd = 1.0
    for reps in (1, 2, 3):
        qd = QDrift(reps=reps, seed=5)
        res = qd.expand(_make_gate(op, time=time))
        expected = math.ceil(2 * lambd ** 2 * time ** 2 * reps)
        assert len(res) == expected

def test_qsc_r1_expand_preserve_order_false_reorders_s3_6():
    """preserve_order=False must still return the same multiset of paulis."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.25), ('Z', 0.25)])
    qd_keep = QDrift(seed=11, preserve_order=True)
    qd_reorder = QDrift(seed=11, preserve_order=False)
    res_keep = qd_keep.expand(_make_gate(op, time=1.0))
    res_reorder = qd_reorder.expand(_make_gate(op, time=1.0))
    assert len(res_keep) == len(res_reorder)
    key = lambda e: (e[0], tuple(e[1]), round(e[2], 12))
    assert sorted(map(key, res_keep)) == sorted(map(key, res_reorder))

def test_qsc_r1_expand_seed_determinism_s3_7():
    """Same seed must produce identical sampled sequences."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.25), ('Z', 0.25)])
    a = QDrift(seed=123).expand(_make_gate(op, time=1.0))
    b = QDrift(seed=123).expand(_make_gate(op, time=1.0))
    assert a == b

def test_qsc_r1_expand_different_seeds_differ_s3_8():
    """Different seeds should (with high probability) produce different sequences."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.25), ('Z', 0.25)])
    a = QDrift(seed=1).expand(_make_gate(op, time=1.0))
    b = QDrift(seed=2).expand(_make_gate(op, time=1.0))
    assert a != b

def test_qsc_r1_expand_fractional_time_nonzero_imaginary_phase_s3_9():
    """Fractional time must produce a non-trivial unitary with nonzero imaginary
    components in the resulting circuit operator."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)])
    qd = QDrift(seed=42)
    res = qd.expand(_make_gate(op, time=0.37))
    qc = QuantumCircuit(1)
    for pstr, qidx, t in res:
        qc.rx(2 * t, qidx[0]) if pstr == 'X' else qc.rz(2 * t, qidx[0])
    U = Operator(qc).data
    assert np.max(np.abs(U.imag)) > 1e-06

def test_qsc_r1_expand_multiqubit_qubit_indices_s3_10():
    """Multi-qubit Pauli strings must carry correct qubit index lists."""
    op = SparsePauliOp.from_list([('XZ', 0.5), ('YI', 0.5)])
    qd = QDrift(seed=9)
    res = qd.expand(_make_gate(op, time=1.0))
    for pstr, qidx, t in res:
        assert len(pstr) == len(qidx)
        if pstr == 'XZ':
            assert qidx == [0, 1]
        elif pstr == 'YI':
            assert qidx == [0]

def test_qsc_r1_expand_adjoint_negates_time_s3_11():
    """expanding with -time should give the adjoint evolution (times negated)."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)])
    qd = QDrift(seed=42)
    res_pos = qd.expand(_make_gate(op, time=0.5))
    qd2 = QDrift(seed=42)
    res_neg = qd2.expand(_make_gate(op, time=-0.5))
    assert len(res_pos) == len(res_neg)
    for (p1, q1, t1), (p2, q2, t2) in zip(res_pos, res_neg):
        assert p1 == p2 and q1 == q2
        assert np.isclose(t1, -t2, rtol=1e-12, atol=1e-12)

def test_qsc_r1_expand_noncommuting_paulis_s3_12():
    """Non-commuting X and Z: sampled sequence must contain both."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)])
    qd = QDrift(reps=5, seed=42)
    res = qd.expand(_make_gate(op, time=1.0))
    labels = {p for p, _, _ in res}
    assert labels == {'X', 'Z'}

def test_qsc_r1_constructor_default_seed_nondeterministic_s3_13():
    """Without a seed, two QDrift instances should generally differ."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.25), ('Z', 0.25)])
    a = QDrift().expand(_make_gate(op, time=1.0))
    b = QDrift().expand(_make_gate(op, time=1.0))
    assert a != b or len(a) < 2

# === Segment 4 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.evolution.qdrift import QDrift

def _make_gate_s4(op, time=1.0):
    return PauliEvolutionGate(op, time=time)

def test_qsc_r1_expand_sign_preserved_for_negative_coeffs_s4_1():
    """Negative coefficients must produce negative rescaled times (sign preserved)."""
    op = SparsePauliOp.from_list([('X', -0.5), ('Z', 0.5)])
    qd = QDrift(seed=7)
    res = qd.expand(_make_gate_s4(op, time=1.0))
    signs = {np.sign(t) for _, _, t in res}
    coeff_sign = {}
    for pstr, coeff in zip(op.paulis.to_labels(), op.coeffs):
        stripped = ''.join((c for c in pstr if c != 'I'))
        coeff_sign[stripped] = np.sign(np.real(coeff))
    for pstr, qidx, t in res:
        assert np.sign(t) == coeff_sign[pstr]

def test_qsc_r1_expand_requires_real_coefficients_s4_2():
    """Complex coefficients must raise an error (ValueError from PauliEvolutionGate)."""
    op = SparsePauliOp.from_list([('X', 0.5 + 0.5j)])
    with pytest.raises((QiskitError, ValueError)):
        _make_gate_s4(op, time=1.0)

def test_qsc_r1_expand_identity_pauli_only_s4_3():
    """A single identity Pauli with nonzero coeff: pauli string is empty."""
    op = SparsePauliOp.from_list([('I', 0.5)])
    qd = QDrift(seed=42)
    res = qd.expand(_make_gate_s4(op, time=1.0))
    assert len(res) == 1
    pstr, qidx, t = res[0]
    assert pstr == ''
    assert qidx == []
    assert np.isclose(t, 2 * 0.5 / 1 * 1.0, rtol=1e-12)

# === Segment 5 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.evolution.qdrift import QDrift

def test_qsc_r2_expand_identity_returns_empty_s5_1():
    """lambd == 0 branch: zero operator -> empty list."""
    op = SparsePauliOp.from_list([('X', 0.0), ('Z', 0.0)])
    evo = PauliEvolutionGate(op, time=1.0)
    qd = QDrift(reps=1, seed=42)
    assert qd.expand(evo) == []

def test_qsc_r2_expand_zero_time_returns_empty_s5_2():
    """time == 0 branch -> empty list."""
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 2.0)])
    evo = PauliEvolutionGate(op, time=0.0)
    qd = QDrift(reps=1, seed=42)
    assert qd.expand(evo) == []

def test_qsc_r2_expand_sign_preserved_s5_3():
    """Sign of sampled coefficient matches sign of original Pauli coefficient."""
    op = SparsePauliOp.from_list([('X', -1.0), ('Z', 2.0)])
    evo = PauliEvolutionGate(op, time=1.0)
    qd = QDrift(reps=1, seed=42)
    sampled = qd.expand(evo)
    for pauli_str, _, coeff in sampled:
        if pauli_str == 'X':
            assert coeff < 0
        else:
            assert coeff > 0

def test_qsc_r2_expand_deterministic_with_seed_s5_4():
    """Same seed -> identical sampled output."""
    op = SparsePauliOp.from_list([('X', 1.0), ('Y', 1.0), ('Z', 1.0)])
    evo = PauliEvolutionGate(op, time=0.7)
    a = QDrift(reps=2, seed=123).expand(evo)
    b = QDrift(reps=2, seed=123).expand(evo)
    assert a == b

def test_qsc_r2_expand_list_of_operators_s5_5():
    """List of SparsePauliOp inputs are chained via to_sparse_list."""
    op1 = SparsePauliOp.from_list([('X', 1.0)])
    op2 = SparsePauliOp.from_list([('Z', 2.0)])
    evo = PauliEvolutionGate([op1, op2], time=0.5)
    qd = QDrift(reps=1, seed=42)
    sampled = qd.expand(evo)
    lambd = 3.0
    num_gates = math.ceil(2 * lambd ** 2 * 0.5 ** 2 * 1)
    assert len(sampled) == num_gates
    for pauli_str, _, _ in sampled:
        assert pauli_str in ('X', 'Z')

def test_qsc_r2_expand_preserve_order_false_s5_6():
    """preserve_order=False path invokes reorder_paulis and still returns valid tuples."""
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    evo = PauliEvolutionGate(op, time=1.0)
    qd = QDrift(reps=1, seed=42, preserve_order=False)
    sampled = qd.expand(evo)
    assert len(sampled) > 0
    for pauli_str, qubits, coeff in sampled:
        assert pauli_str in ('X', 'Z')
        assert isinstance(qubits, (list, tuple))
        assert np.isreal(coeff)

def test_qsc_r2_expand_weights_proportional_sampling_s5_7():
    """Statistical check: sampling frequencies roughly match weights/lambd."""
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 9.0)])
    evo = PauliEvolutionGate(op, time=1.0)
    qd = QDrift(reps=200, seed=42)
    sampled = qd.expand(evo)
    n_x = sum((1 for s, _, _ in sampled if s == 'X'))
    n_z = sum((1 for s, _, _ in sampled if s == 'Z'))
    total = n_x + n_z
    assert total == len(sampled)
    assert abs(n_x / total - 0.1) < 0.05
    assert abs(n_z / total - 0.9) < 0.05

# === Segment 6 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.evolution.qdrift import QDrift

def test_qsc_r2_expand_num_gates_and_rescaled_time_s6_1():
    """Exact num_gates = ceil(2 * lambd^2 * time^2 * reps) and rescaled_time formula."""
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 2.0)])
    time = 0.5
    reps = 3
    evo = PauliEvolutionGate(op, time=time)
    qd = QDrift(reps=reps, seed=42)
    sampled = qd.expand(evo)
    lambd = 3.0
    num_gates = math.ceil(2 * lambd ** 2 * time ** 2 * reps)
    assert len(sampled) == num_gates
    rescaled_time = 2 * lambd / num_gates * time
    for pauli_str, qubits, coeff in sampled:
        assert pauli_str in ('X', 'Z')
        assert tuple(qubits) == (0,)
        assert abs(abs(coeff) - rescaled_time) < 1e-12
