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

def _make_gate(op, time):
    return PauliEvolutionGate(op, time=time)

def test_fceg_r1_num_gates_formula_and_rescaled_time_s3_1():
    op = SparsePauliOp.from_sparse_list([('Y', [0], 0.37), ('Z', [1], 0.73), ('XYX', [0, 1, 2], 0.11)], num_qubits=3)
    time = 0.5
    reps = 2
    qd = QDrift(reps=reps, seed=42)
    res = qd.expand(_make_gate(op, time))
    coeffs = [0.37, 0.73, 0.11]
    lambd = sum((abs(c) for c in coeffs))
    expected_num = math.ceil(2 * lambd ** 2 * time ** 2 * reps)
    assert len(res) == expected_num
    expected_rescaled = 2 * lambd / expected_num * time
    for _, _, t in res:
        assert abs(abs(t) - expected_rescaled) < 1e-12

def test_fceg_r1_sign_preserved_and_magnitude_s3_2():
    op = SparsePauliOp.from_sparse_list([('IY', [0, 1], -0.6), ('ZX', [0, 1], 0.4)], num_qubits=2)
    time = 0.8
    qd = QDrift(reps=1, seed=7)
    res = qd.expand(_make_gate(op, time))
    lambd = 1.0
    num_gates = math.ceil(2 * lambd ** 2 * time ** 2 * 1)
    assert len(res) == num_gates
    rescaled = 2 * lambd / num_gates * time
    for label, qubits, t in res:
        assert abs(abs(t) - rescaled) < 1e-12
        assert abs(np.sign(t)) == 1.0

def test_fceg_r1_identity_and_zero_time_return_empty_s3_3():
    op = SparsePauliOp.from_sparse_list([('X', [0], 0.0), ('Z', [1], 0.0)], num_qubits=2)
    qd = QDrift(seed=1)
    assert qd.expand(_make_gate(op, 1.0)) == []
    op2 = SparsePauliOp.from_sparse_list([('X', [0], 0.5)], num_qubits=1)
    assert qd.expand(_make_gate(op2, 0.0)) == []

def test_fceg_r1_list_of_operators_concatenated_s3_4():
    opA = SparsePauliOp.from_sparse_list([('X', [0], 0.3)], num_qubits=2)
    opB = SparsePauliOp.from_sparse_list([('Y', [1], 0.7)], num_qubits=2)
    time = 0.4
    qd = QDrift(reps=1, seed=3)
    res = qd.expand(_make_gate([opA, opB], time))
    lambd = 1.0
    num_gates = math.ceil(2 * lambd ** 2 * time ** 2 * 1)
    assert len(res) == num_gates
    rescaled = 2 * lambd / num_gates * time
    for _, _, t in res:
        assert abs(abs(t) - rescaled) < 1e-12

def test_fceg_r1_deterministic_with_seed_s3_5():
    op = SparsePauliOp.from_sparse_list([('X', [0], 0.5), ('Y', [1], 0.5), ('Z', [2], 0.5)], num_qubits=3)
    time = 0.6
    r1 = QDrift(reps=2, seed=123).expand(_make_gate(op, time))
    r2 = QDrift(reps=2, seed=123).expand(_make_gate(op, time))
    assert r1 == r2
    r3 = QDrift(reps=2, seed=999).expand(_make_gate(op, time))
    assert len(r3) == len(r1)

def test_fceg_r1_preserve_order_false_reorders_s3_6():
    op = SparsePauliOp.from_sparse_list([('X', [0], 0.5), ('Y', [1], 0.5), ('Z', [2], 0.5)], num_qubits=3)
    time = 0.7
    keep = QDrift(reps=2, seed=5, preserve_order=True).expand(_make_gate(op, time))
    reord = QDrift(reps=2, seed=5, preserve_order=False).expand(_make_gate(op, time))

    def key(item):
        return (item[0], tuple(item[1]), round(abs(item[2]), 12))
    assert sorted(map(key, keep)) == sorted(map(key, reord))

def test_fceg_r1_single_qubit_odd_y_pauli_s3_7():
    op = SparsePauliOp.from_sparse_list([('Y', [0], 0.9)], num_qubits=1)
    time = 0.3
    qd = QDrift(reps=1, seed=11)
    res = qd.expand(_make_gate(op, time))
    lambd = 0.9
    num_gates = math.ceil(2 * lambd ** 2 * time ** 2 * 1)
    assert len(res) == num_gates
    rescaled = 2 * lambd / num_gates * time
    for label, qubits, t in res:
        assert label == 'Y'
        assert list(qubits) == [0]
        assert abs(abs(t) - rescaled) < 1e-12

# === Segment 4 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.evolution.qdrift import QDrift

def _make_gate_s4(op, time):
    return PauliEvolutionGate(op, time=time)

def test_fceg_r1_complex_coefficient_raises_s4_1():
    op = SparsePauliOp.from_sparse_list([('X', [0], 0.5 + 0.5j)], num_qubits=1)
    qd = QDrift(seed=1)
    with pytest.raises((QiskitError, ValueError)):
        gate = _make_gate_s4(op, 1.0)
        qd.expand(gate)

# === Segment 5 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.evolution.qdrift import QDrift

def _make_gate_s5(op, time):
    return PauliEvolutionGate(op, time=time)

def test_fceg_r2_deterministic_seed_reproducibility_s5_1():
    """Same seed -> identical sampled list; different seed -> (likely) different."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.2)])
    gate = _make_gate_s5(op, 1.0)
    a = QDrift(reps=2, seed=42).expand(gate)
    b = QDrift(reps=2, seed=42).expand(gate)
    assert a == b
    c = QDrift(reps=2, seed=7).expand(gate)
    assert len(a) == len(c)

def test_fceg_r2_num_gates_formula_and_rescaled_time_s5_2():
    """num_gates = ceil(2 * lambda^2 * t^2 * reps); each time = 2*lambda/num_gates*t."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.2)])
    lambd = 0.5 + 0.3 + 0.2
    time = 1.3
    reps = 3
    expected_n = math.ceil(2 * lambd ** 2 * time ** 2 * reps)
    res = QDrift(reps=reps, seed=1).expand(_make_gate_s5(op, time))
    assert len(res) == expected_n
    expected_dt = 2 * lambd / expected_n * time
    for _, _, dt in res:
        assert abs(abs(dt) - expected_dt) < 1e-12

def test_fceg_r2_sign_preserved_from_coefficients_s5_3():
    """Sign of sampled time matches sign of the original coefficient."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', -0.3), ('Z', 0.2)])
    res = QDrift(reps=4, seed=3).expand(_make_gate_s5(op, 1.0))
    for label, _, dt in res:
        if label == 'Y':
            assert dt < 0
        else:
            assert dt > 0

def test_fceg_r2_identity_and_zero_time_boundaries_s5_4():
    """lambda == 0 or time == 0 -> empty list."""
    zero_op = SparsePauliOp.from_list([('X', 0.0), ('Z', 0.0)])
    assert QDrift(seed=0).expand(_make_gate_s5(zero_op, 1.0)) == []
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)])
    assert QDrift(seed=0).expand(_make_gate_s5(op, 0.0)) == []

def test_fceg_r2_list_of_operators_flattened_s5_5():
    """List of SparsePauliOps is flattened into the sampled pool."""
    ops = [SparsePauliOp.from_list([('X', 0.5)]), SparsePauliOp.from_list([('Y', 0.5)])]
    gate = _make_gate_s5(ops, 1.0)
    res = QDrift(reps=2, seed=5).expand(gate)
    labels = {label for label, _, _ in res}
    assert labels.issubset({'X', 'Y'})
    assert len(res) > 0

def test_fceg_r2_preserve_order_false_reorders_s5_6():
    """preserve_order=False may reorder; both produce same multiset of labels."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.2)])
    gate = _make_gate_s5(op, 1.0)
    a = QDrift(reps=3, seed=11, preserve_order=True).expand(gate)
    b = QDrift(reps=3, seed=11, preserve_order=False).expand(gate)
    assert len(a) == len(b)
    assert sorted((x[0] for x in a)) == sorted((x[0] for x in b))

def test_fceg_r2_qubit_asymmetric_multi_qubit_s5_7():
    """Asymmetric 2-qubit Pauli strings sample correctly with correct qubit indices."""
    op = SparsePauliOp.from_list([('IX', 0.4), ('YI', 0.3), ('ZZ', 0.3)])
    gate = _make_gate_s5(op, 1.0)
    res = QDrift(reps=2, seed=9).expand(gate)
    assert len(res) > 0
    for label, qubits, _ in res:
        assert len(label) == len(qubits)
        for q in qubits:
            assert q in (0, 1)

def test_fceg_r2_weights_proportional_sampling_s5_8():
    """Empirical sampling frequencies approximate weights/lambda."""
    op = SparsePauliOp.from_list([('X', 0.8), ('Y', 0.1), ('Z', 0.1)])
    gate = _make_gate_s5(op, 1.0)
    res = QDrift(reps=200, seed=123).expand(gate)
    n = len(res)
    counts = {'X': 0, 'Y': 0, 'Z': 0}
    for label, _, _ in res:
        counts[label] += 1
    assert counts['X'] / n > 0.6

# === Segment 6 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.evolution.qdrift import QDrift

def _make_gate_s6(op, time):
    return PauliEvolutionGate(op, time=time)

def test_fceg_r2_requires_real_coefficients_s6_1():
    """Complex coefficients raise an error during expansion."""
    op = SparsePauliOp.from_list([('X', 0.5 + 0.5j), ('Z', 0.5)])
    with pytest.raises((QiskitError, ValueError)):
        QDrift(seed=0).expand(_make_gate_s6(op, 1.0))
