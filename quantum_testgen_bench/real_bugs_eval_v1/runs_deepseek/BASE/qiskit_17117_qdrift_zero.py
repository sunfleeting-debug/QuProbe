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
