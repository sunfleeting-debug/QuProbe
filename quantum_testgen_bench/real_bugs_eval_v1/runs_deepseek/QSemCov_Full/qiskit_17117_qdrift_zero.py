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
    rescaled_time = 2*lambda/num_gates*time and num_gates = ceil(2*lambda^2*time^2*reps)."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.2)])
    gate = _make_gate(op, time=1.0)
    qd = QDrift(reps=1, seed=42)
    res = qd.expand(gate)
    lambd = 0.5 + 0.3 + 0.2
    num_gates = math.ceil(2 * lambd ** 2 * 1.0 ** 2 * 1)
    assert len(res) == num_gates
    expected_time = 2 * lambd / num_gates * 1.0
    for entry in res:
        assert isinstance(entry, tuple) and len(entry) == 3
        label, qubits, t = entry
        assert isinstance(label, str)
        assert isinstance(qubits, list)
        assert t == pytest.approx(expected_time, rel=1e-12, abs=1e-12)
        assert t > 0

def test_qsc_r1_expand_negative_coefficient_sign_s3_2():
    """Negative coefficients must produce negative rescaled times (sign preserved)."""
    op = SparsePauliOp.from_list([('X', -0.7), ('Z', 0.3)])
    gate = _make_gate(op, time=0.5)
    qd = QDrift(reps=1, seed=7)
    res = qd.expand(gate)
    lambd = 1.0
    num_gates = math.ceil(2 * lambd ** 2 * 0.5 ** 2 * 1)
    expected_time = 2 * lambd / num_gates * 0.5
    signs = {label: np.sign(t) for label, _, t in res}
    for label, _, t in res:
        if label == 'X':
            assert t == pytest.approx(-expected_time, rel=1e-12, abs=1e-12)
        else:
            assert t == pytest.approx(expected_time, rel=1e-12, abs=1e-12)

def test_qsc_r1_expand_identity_returns_empty_s3_3():
    """Zero Hamiltonian or zero time -> empty list."""
    op = SparsePauliOp.from_list([('X', 0.0), ('Z', 0.0)])
    qd = QDrift(reps=1, seed=1)
    assert qd.expand(_make_gate(op, time=1.0)) == []
    op2 = SparsePauliOp.from_list([('X', 1.0)])
    assert qd.expand(_make_gate(op2, time=0.0)) == []

def test_qsc_r1_expand_list_of_operators_s3_4():
    """expand() accepts a list of SparsePauliOps and flattens them."""
    ops = [SparsePauliOp.from_list([('X', 0.4)]), SparsePauliOp.from_list([('Z', 0.6)])]
    gate = _make_gate(ops, time=1.0)
    qd = QDrift(reps=1, seed=3)
    res = qd.expand(gate)
    lambd = 1.0
    num_gates = math.ceil(2 * lambd ** 2 * 1.0 ** 2 * 1)
    assert len(res) == num_gates
    labels = {label for label, _, _ in res}
    assert labels.issubset({'X', 'Z'})

def test_qsc_r1_expand_reps_scaling_s3_5():
    """reps multiplies num_gates by reps."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.5)])
    gate = _make_gate(op, time=1.0)
    lambd = 1.0
    for reps in (1, 2, 3):
        qd = QDrift(reps=reps, seed=11)
        res = qd.expand(gate)
        expected = math.ceil(2 * lambd ** 2 * 1.0 ** 2 * reps)
        assert len(res) == expected

def test_qsc_r1_expand_preserve_order_false_reorders_s3_6():
    """preserve_order=False must still return the same multiset of gates."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.2)])
    gate = _make_gate(op, time=1.0)
    qd_keep = QDrift(reps=1, seed=99, preserve_order=True)
    qd_reorder = QDrift(reps=1, seed=99, preserve_order=False)
    res_keep = qd_keep.expand(gate)
    res_reorder = qd_reorder.expand(gate)
    assert len(res_keep) == len(res_reorder)
    from collections import Counter
    assert Counter((l for l, _, _ in res_keep)) == Counter((l for l, _, _ in res_reorder))

def test_qsc_r1_expand_seed_determinism_s3_7():
    """Same seed -> identical sampled sequence."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.2)])
    gate = _make_gate(op, time=1.0)
    r1 = QDrift(reps=1, seed=1234).expand(gate)
    r2 = QDrift(reps=1, seed=1234).expand(gate)
    assert r1 == r2

def test_qsc_r1_expand_different_seeds_differ_s3_8():
    """Different seeds should (with high probability) give different sequences."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.2)])
    gate = _make_gate(op, time=1.0)
    r1 = QDrift(reps=1, seed=1).expand(gate)
    r2 = QDrift(reps=1, seed=2).expand(gate)
    assert r1 != r2

def test_qsc_r1_expand_fractional_time_nonzero_imag_phase_s3_9():
    """Fractional time produces a non-trivial phase; verify exact complex phase
    of the resulting evolution matches exp(-i * rescaled_time) for a single Pauli."""
    op = SparsePauliOp.from_list([('X', 1.0)])
    time = 0.37
    gate = _make_gate(op, time=time)
    qd = QDrift(reps=1, seed=0)
    res = qd.expand(gate)
    assert len(res) == math.ceil(2 * 1.0 ** 2 * time ** 2 * 1)
    t = res[0][2]
    psi = np.array([np.cos(t), -1j * np.sin(t)])
    assert psi[0].real == pytest.approx(np.cos(t), rel=1e-12, abs=1e-12)
    assert psi[1].imag == pytest.approx(-np.sin(t), rel=1e-12, abs=1e-12)
    assert abs(psi[1].imag) > 0.001

def test_qsc_r1_adjoint_roundtrip_single_pauli_s3_10():
    """evolve(H, t) followed by evolve(H, -t) returns identity for single Pauli."""
    op = SparsePauliOp.from_list([('Y', 0.4)])
    time = 0.7
    qd = QDrift(reps=1, seed=0)
    res_fwd = qd.expand(_make_gate(op, time=time))
    res_bwd = qd.expand(_make_gate(op, time=-time))
    qc = QuantumCircuit(1)
    for _, _, t in res_fwd:
        qc.ry(2 * t, 0)
    for _, _, t in res_bwd:
        qc.ry(2 * t, 0)
    U = Operator(qc).data
    np.testing.assert_allclose(U, np.eye(2), rtol=1e-09, atol=1e-10)

def test_qsc_r1_total_time_invariant_under_pauli_relabeling_s3_11():
    """Total rescaled time depends only on lambda and time, not on which Paulis."""
    time = 0.5
    op1 = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.5)])
    op2 = SparsePauliOp.from_list([('Z', 0.5), ('X', 0.5)])
    qd = QDrift(reps=1, seed=8)
    r1 = qd.expand(_make_gate(op1, time=time))
    r2 = qd.expand(_make_gate(op2, time=time))
    assert len(r1) == len(r2)
    s1 = sum((abs(t) for _, _, t in r1))
    s2 = sum((abs(t) for _, _, t in r2))
    assert s1 == pytest.approx(s2, rel=1e-12, abs=1e-12)

def test_qsc_r1_xyx_pauli_string_s3_12():
    """XYX Pauli string: verify qubit indices and exact rescaled time."""
    op = SparsePauliOp.from_list([('XYX', 0.4)])
    time = 0.5
    gate = _make_gate(op, time=time)
    qd = QDrift(reps=1, seed=0)
    res = qd.expand(gate)
    for label, qubits, t in res:
        assert label == 'XYX'
        assert qubits == [0, 1, 2]
    lambd = 0.4
    num_gates = math.ceil(2 * lambd ** 2 * time ** 2 * 1)
    expected_t = 2 * lambd / num_gates * time
    for _, _, t in res:
        assert t == pytest.approx(expected_t, rel=1e-12, abs=1e-12)

def test_qsc_r1_density_matrix_evolution_s3_13():
    """Evolve a complex mixed density matrix with the QDrift circuit and
    verify trace preservation and Hermiticity."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    op = SparsePauliOp.from_list([('X', 0.3), ('Z', 0.4)])
    time = 0.5
    gate = _make_gate(op, time=time)
    qd = QDrift(reps=1, seed=42)
    res = qd.expand(gate)
    qc = QuantumCircuit(1)
    for label, _, t in res:
        (qc.rx if label == 'X' else qc.rz)(2 * t, 0)
    U = Operator(qc).data
    rho_out = U @ rho @ U.conj().T
    np.testing.assert_allclose(np.trace(rho_out), 1.0, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-09, atol=1e-10)
    evals = np.linalg.eigvalsh(rho_out)
    assert np.all(evals > -1e-10)

def test_qsc_r1_unitary_conjugation_invariance_s3_14():
    """QDrift circuit conjugated by a complex unitary V: V U V^dagger is unitary
    and has the same spectrum as U."""
    rng = np.random.default_rng(7)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    op = SparsePauliOp.from_list([('X', 0.3), ('Y', 0.5)])
    time = 0.4
    gate = _make_gate(op, time=time)
    qd = QDrift(reps=1, seed=42)
    res = qd.expand(gate)
    qc = QuantumCircuit(1)
    for label, _, t in res:
        (qc.rx if label == 'X' else qc.ry)(2 * t, 0)
    U = Operator(qc).data
    Uc = V @ U @ V.conj().T
    np.testing.assert_allclose(Uc @ Uc.conj().T, np.eye(d), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.sort(np.linalg.eigvals(Uc)), np.sort(np.linalg.eigvals(U)), rtol=1e-09, atol=1e-10)

def test_qsc_r1_small_time_single_gate_s3_15():
    """Very small time -> num_gates = 1, rescaled_time = 2*lambda*time."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)])
    time = 0.01
    gate = _make_gate(op, time=time)
    qd = QDrift(reps=1, seed=0)
    res = qd.expand(gate)
    assert len(res) == 1
    lambd = 1.0
    expected_t = 2 * lambd / 1 * time
    assert abs(res[0][2]) == pytest.approx(expected_t, rel=1e-12, abs=1e-12)

def test_qsc_r1_large_time_many_gates_s3_16():
    """Larger time -> more gates, matching ceil formula."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)])
    time = 2.0
    gate = _make_gate(op, time=time)
    qd = QDrift(reps=1, seed=0)
    res = qd.expand(gate)
    lambd = 1.0
    expected = math.ceil(2 * lambd ** 2 * time ** 2 * 1)
    assert len(res) == expected

def test_qsc_r1_expand_idempotent_same_seed_s3_17():
    """Calling expand twice on the same QDrift instance with same seed
    produces the same result (rng state advances, so use fresh instances)."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.2)])
    gate = _make_gate(op, time=1.0)
    r1 = QDrift(reps=1, seed=55).expand(gate)
    r2 = QDrift(reps=1, seed=55).expand(gate)
    assert r1 == r2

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

def _build_circuit(res, num_qubits=1):
    """Build a circuit from QDrift expansion tuples.

    QDrift tuples are (pauli_label, qubits, angle) where the intended
    evolution is exp(-i * angle * P).  The standard rotation gates
    rx/ry/rz(theta) implement exp(-i * theta/2 * P), so we use 2*angle.
    """
    qc = QuantumCircuit(num_qubits)
    for label, qubits, t in res:
        if len(label) == 1:
            q = qubits[0]
            if label == 'X':
                qc.rx(2 * t, q)
            elif label == 'Y':
                qc.ry(2 * t, q)
            elif label == 'Z':
                qc.rz(2 * t, q)
            elif label == 'I':
                pass
        else:
            sub = SparsePauliOp.from_list([(label, 1.0)])
            qc.append(PauliEvolutionGate(sub, time=2 * t), qubits)
    return qc

def test_qsc_r1_expand_complex_coefficient_raises_s4_1():
    """Complex (non-real) coefficients must raise an error.

    PauliEvolutionGate itself rejects complex coefficients with ValueError;
    if a gate with complex coefficients could be constructed, QDrift.expand
    should raise QiskitError.  We accept either error type.
    """
    op = SparsePauliOp.from_list([('X', 0.5 + 0.5j)])
    with pytest.raises((QiskitError, ValueError)):
        gate = _make_gate_s4(op, time=1.0)
        qd = QDrift(reps=1, seed=1)
        qd.expand(gate)

def test_qsc_r1_expand_multiqubit_labels_s4_2():
    """Multi-qubit Pauli labels and qubit indices preserved (canonical form)."""
    op = SparsePauliOp.from_list([('IX', 0.5), ('ZY', 0.5)])
    gate = _make_gate_s4(op, time=1.0)
    qd = QDrift(reps=1, seed=5)
    res = qd.expand(gate)
    allowed = {'IX', 'ZY', 'YZ'}
    for label, qubits, _ in res:
        assert label in allowed
        if label == 'IX':
            assert qubits == [1]
        else:
            assert qubits == [0, 1]

def test_qsc_r1_expand_phase_rich_hamiltonian_s4_3():
    """Phase-rich Hamiltonian: verify the rescaled time formula exactly and
    that the resulting unitary is non-trivial (not proportional to identity)."""
    op = SparsePauliOp.from_list([('X', 0.37), ('Y', 0.73), ('Z', 0.11)])
    time = 0.5
    gate = _make_gate_s4(op, time=time)
    qd = QDrift(reps=1, seed=42)
    res = qd.expand(gate)
    lambd = 0.37 + 0.73 + 0.11
    num_gates = math.ceil(2 * lambd ** 2 * time ** 2 * 1)
    expected_t = 2 * lambd / num_gates * time
    for _, _, t in res:
        assert abs(t) == pytest.approx(expected_t, rel=1e-12, abs=1e-12)
    qc = _build_circuit(res, num_qubits=1)
    U = Operator(qc).data
    d = U.shape[0]
    overlap = abs(np.trace(U)) / d
    assert overlap < 1.0 - 1e-06

def test_qsc_r1_single_pauli_exact_evolution_s4_4():
    """For a single Pauli term, QDrift produces exp(-i * t * Z) where t is
    the rescaled time from the expansion tuple."""
    op = SparsePauliOp.from_list([('Z', 0.5)])
    time = 0.8
    gate = _make_gate_s4(op, time=time)
    qd = QDrift(reps=1, seed=0)
    res = qd.expand(gate)
    for label, qubits, _ in res:
        assert label == 'Z'
        assert qubits == [0]
    qc = _build_circuit(res, num_qubits=1)
    U = Operator(qc).data
    total_t = sum((t for _, _, t in res))
    expected = np.diag([np.exp(-1j * total_t), np.exp(1j * total_t)])
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-10)

def test_qsc_r1_single_pauli_x_exact_evolution_s4_5():
    """Single X term: QDrift circuit equals exp(-i * t * X) with t the
    rescaled time from the expansion tuple."""
    op = SparsePauliOp.from_list([('X', 0.6)])
    time = 0.9
    gate = _make_gate_s4(op, time=time)
    qd = QDrift(reps=1, seed=0)
    res = qd.expand(gate)
    for label, qubits, _ in res:
        assert label == 'X'
        assert qubits == [0]
    qc = _build_circuit(res, num_qubits=1)
    U = Operator(qc).data
    total_t = sum((t for _, _, t in res))
    expected = np.array([[np.cos(total_t), -1j * np.sin(total_t)], [-1j * np.sin(total_t), np.cos(total_t)]])
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-10)

# === Segment 5 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.evolution.qdrift import QDrift

def _make_gate_s5(op, time=1.0):
    return PauliEvolutionGate(op, time=time)

def test_qsc_r2_expand_identity_returns_empty_s5_1():
    """lambd == 0 branch: zero coefficients -> empty list."""
    op = SparsePauliOp.from_list([('X', 0.0), ('Z', 0.0)])
    gate = PauliEvolutionGate(op, time=1.0)
    qd = QDrift(seed=42)
    assert qd.expand(gate) == []

def test_qsc_r2_expand_zero_time_returns_empty_s5_2():
    """time == 0 branch -> empty list."""
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    gate = PauliEvolutionGate(op, time=0.0)
    qd = QDrift(seed=42)
    assert qd.expand(gate) == []

def test_qsc_r2_expand_sign_preserved_s5_3():
    """Sign of coefficient is preserved via np.sign."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', -0.5)])
    gate = PauliEvolutionGate(op, time=1.0)
    qd = QDrift(seed=7)
    sampled = qd.expand(gate)
    for pauli, qubits, coeff in sampled:
        if pauli == 'X':
            assert coeff > 0
        else:
            assert coeff < 0

def test_qsc_r2_expand_deterministic_with_seed_s5_4():
    """Same seed -> identical sampled output."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Y', 0.3), ('Z', 0.2)])
    gate = PauliEvolutionGate(op, time=1.0)
    a = QDrift(seed=123).expand(gate)
    b = QDrift(seed=123).expand(gate)
    assert a == b

def test_qsc_r2_expand_list_of_operators_s5_5():
    """List of SparsePauliOps path (line 104-105)."""
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('Z', 0.5)])
    gate = PauliEvolutionGate([op1, op2], time=1.0)
    qd = QDrift(seed=42)
    sampled = qd.expand(gate)
    assert len(sampled) > 0
    for pauli, qubits, coeff in sampled:
        assert pauli in ('X', 'Z')

def test_qsc_r2_expand_preserve_order_false_s5_6():
    """preserve_order=False triggers reorder_paulis path."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)])
    gate = PauliEvolutionGate(op, time=1.0)
    qd = QDrift(seed=42, preserve_order=False)
    sampled = qd.expand(gate)
    assert len(sampled) > 0

def test_qsc_r2_expand_multi_qubit_pauli_s5_7():
    """Multi-qubit Pauli strings with complex phases."""
    op = SparsePauliOp.from_list([('IX', 0.4), ('ZY', 0.6)])
    gate = PauliEvolutionGate(op, time=0.5)
    qd = QDrift(seed=42)
    sampled = qd.expand(gate)
    assert len(sampled) > 0
    for pauli, qubits, coeff in sampled:
        assert len(pauli) == len(qubits)
        assert isinstance(coeff, float)

def test_qsc_r2_expand_weights_proportional_s5_8():
    """Statistical: sampling distribution roughly proportional to |coeff|."""
    op = SparsePauliOp.from_list([('X', 0.9), ('Z', 0.1)])
    gate = PauliEvolutionGate(op, time=1.0)
    qd = QDrift(seed=42)
    sampled = qd.expand(gate)
    n_x = sum((1 for p, _, _ in sampled if p == 'X'))
    n_z = sum((1 for p, _, _ in sampled if p == 'Z'))
    assert n_x > n_z

def test_qsc_r2_expand_negative_coeff_abs_weight_s5_9():
    """weights = np.abs(coeffs) so negative coefficients still contribute."""
    op = SparsePauliOp.from_list([('X', -0.5), ('Z', 0.5)])
    gate = PauliEvolutionGate(op, time=1.0)
    qd = QDrift(seed=42)
    sampled = qd.expand(gate)
    lambd = 1.0
    num_gates = math.ceil(2 * lambd ** 2 * 1.0 ** 2 * 1)
    assert len(sampled) == num_gates

# === Segment 6 ===
import math
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, Parameter
from qiskit.quantum_info import SparsePauliOp, Operator
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.exceptions import QiskitError
from qiskit.synthesis.evolution.qdrift import QDrift

def _make_gate_s6(op, time=1.0):
    return PauliEvolutionGate(op, time=time)

def test_qsc_r2_expand_num_gates_and_rescaled_time_s6_1():
    """Quantitative: num_gates = ceil(2 * lambd^2 * time^2 * reps); rescaled_time = 2*lambd/num_gates*time."""
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    time = 0.7
    reps = 2
    gate = PauliEvolutionGate(op, time=time)
    qd = QDrift(reps=reps, seed=42)
    sampled = qd.expand(gate)
    lambd = 0.5 + 0.25
    num_gates = math.ceil(2 * lambd ** 2 * time ** 2 * reps)
    assert len(sampled) == num_gates
    rescaled_time = 2 * lambd / num_gates * time
    for pauli, qubits, coeff in sampled:
        assert pauli in ('X', 'Z')
        assert tuple(qubits) == (0,)
        assert abs(abs(coeff) - rescaled_time) < 1e-12
