# === Segment 0 ===
import importlib
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def _unitary_of_ops(ops, qubits):
    circuit = cirq.Circuit(ops)
    return circuit.unitary(qubit_order=qubits)

def test_quantum_shannon_decomposition_non_unitary_raises_s0_1():
    """Covers lines 87-88: non-unitary input raises ValueError."""
    q = cirq.LineQubit.range(1)
    bad = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(q, bad))

def test_quantum_shannon_decomposition_bad_shape_raises_s0_2():
    """Covers lines 92-94: non power-of-two shape raises ValueError."""
    q = cirq.LineQubit.range(3)
    bad = np.eye(3, dtype=np.complex128)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(q, bad))

def test_quantum_shannon_decomposition_single_qubit_s0_3():
    """Covers lines 99-102: single-qubit base case."""
    q = cirq.LineQubit.range(1)
    u = cirq.unitary(cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2))
    ops = list(quantum_shannon_decomposition(q, u))
    assert len(ops) > 0
    result = _unitary_of_ops(ops, q)
    cirq.testing.assert_allclose_up_to_global_phase(result, u, atol=1e-06)

def test_quantum_shannon_decomposition_single_qubit_identity_s0_4():
    """Covers the branch where all angles are ~0 (returns nothing)."""
    q = cirq.LineQubit.range(1)
    u = np.eye(2, dtype=np.complex128)
    ops = list(quantum_shannon_decomposition(q, u))
    result = _unitary_of_ops(ops, q) if ops else np.eye(2, dtype=np.complex128)
    cirq.testing.assert_allclose_up_to_global_phase(result, u, atol=1e-06)

def test_quantum_shannon_decomposition_two_qubit_s0_5():
    """Covers the recursive path with a single two-qubit gate (lines 105-149)."""
    q = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    ops = list(quantum_shannon_decomposition(q, u))
    assert len(ops) > 0
    result = _unitary_of_ops(ops, q)
    cirq.testing.assert_allclose_up_to_global_phase(result, u, atol=1e-06)

def test_quantum_shannon_decomposition_three_qubit_s0_6():
    """Covers the recursive path with multiple two-qubit gates (loop lines 117-147)."""
    q = cirq.LineQubit.range(3)
    u = cirq.unitary(cirq.Circuit(cirq.H(q[0]), cirq.CNOT(q[0], q[1]), cirq.T(q[2]), cirq.CNOT(q[1], q[2]), cirq.PhasedXZGate(x_exponent=0.4, z_exponent=0.3, axis_phase_exponent=0.1)(q[0]), cirq.CNOT(q[2], q[0]), cirq.Y(q[1])))
    ops = list(quantum_shannon_decomposition(q, u))
    assert len(ops) > 0
    result = _unitary_of_ops(ops, q)
    cirq.testing.assert_allclose_up_to_global_phase(result, u, atol=1e-05)

def test_quantum_shannon_decomposition_three_qubit_random_s0_7():
    """Covers the recursive path with a random 3-qubit unitary."""
    q = cirq.LineQubit.range(3)
    rng = np.random.RandomState(1234)
    u = cirq.testing.random_unitary(8, random_state=rng)
    ops = list(quantum_shannon_decomposition(q, u))
    assert len(ops) > 0
    result = _unitary_of_ops(ops, q)
    cirq.testing.assert_allclose_up_to_global_phase(result, u, atol=1e-05)

def test_quantum_shannon_decomposition_four_qubit_random_s0_8():
    """Covers deeper recursion with 4 qubits."""
    q = cirq.LineQubit.range(4)
    rng = np.random.RandomState(5678)
    u = cirq.testing.random_unitary(16, random_state=rng)
    ops = list(quantum_shannon_decomposition(q, u))
    assert len(ops) > 0
    result = _unitary_of_ops(ops, q)
    cirq.testing.assert_allclose_up_to_global_phase(result, u, atol=0.0001)

def test_quantum_shannon_decomposition_global_phase_branch_s0_9(monkeypatch):
    """Forces the global-phase-append branches (lines 129-130 and 145-146)."""
    qsd = importlib.import_module('cirq.transformers.analytical_decompositions.quantum_shannon_decomposition')
    q = cirq.LineQubit.range(3)
    rng = np.random.RandomState(99)
    u = cirq.testing.random_unitary(8, random_state=rng)

    def fake_phase_diff(u_mat, ops_list):
        return 0.5
    monkeypatch.setattr(qsd, '_global_phase_difference', fake_phase_diff)
    ops = list(quantum_shannon_decomposition(q, u))
    assert len(ops) > 0
    assert any((isinstance(o.gate, cirq.GlobalPhaseGate) for o in ops))

# === Segment 1 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _msb_demuxer

def test_msb_demuxer_hermitian_branch_s1_1():
    """Exercises the `is_hermitian(u)` True branch (line 305: np.linalg.eigh)."""
    q = cirq.LineQubit.range(3)
    u1 = np.kron(np.eye(2), np.array([[0, 1], [1, 0]], dtype=np.complex128))
    u2 = np.eye(4, dtype=np.complex128)
    u = u1 @ u2.T.conjugate()
    assert np.allclose(u, u.conj().T), 'precondition: u must be Hermitian'
    ops_list = list(_msb_demuxer(q, u1, u2))
    assert len(ops_list) > 0
    for op in ops_list:
        assert isinstance(op, cirq.Operation)
        assert set(op.qubits).issubset(set(q))

def test_msb_demuxer_hermitian_branch_reconstructs_s1_2():
    """Verify the Hermitian-branch decomposition reconstructs the original unitary."""
    q = cirq.LineQubit.range(3)
    h = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
    u1 = np.kron(h, np.eye(2))
    u2 = np.eye(4, dtype=np.complex128)
    u = u1 @ u2.T.conjugate()
    assert np.allclose(u, u.conj().T), 'precondition: u must be Hermitian'
    ops_list = list(_msb_demuxer(q, u1, u2))
    assert len(ops_list) > 0
    circuit = cirq.Circuit(ops_list)
    reconstructed = circuit.unitary(qubit_order=q)
    expected = np.block([[u1, np.zeros((4, 4), dtype=np.complex128)], [np.zeros((4, 4), dtype=np.complex128), u2]])
    assert np.allclose(reconstructed, expected, atol=1e-06)

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition

def test_recursive_decomposition_non_power_of_two_raises_s2_1():
    qubits = cirq.LineQubit.range(3)
    u = np.eye(6, dtype=np.complex128)
    with pytest.raises(ValueError, match='2\\^n x 2\\^n'):
        list(_recursive_decomposition(qubits, u))

def test_recursive_decomposition_too_small_raises_s2_2():
    qubits = cirq.LineQubit.range(1)
    u = np.eye(2, dtype=np.complex128)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, u))

# === Segment 3 ===
import importlib
import numpy as np
import pytest
import cirq
qsd_module = importlib.import_module('cirq.transformers.analytical_decompositions.quantum_shannon_decomposition')
quantum_shannon_decomposition = qsd_module.quantum_shannon_decomposition

def _make_3q_unitary():
    """A generic 3-qubit unitary (8x8) that is not a simple tensor product."""
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.CNOT(q[0], q[1]), cirq.T(q[2]), cirq.CNOT(q[1], q[2]), cirq.ry(0.3)(q[0]), cirq.CZ(q[0], q[2]), cirq.rx(0.7)(q[1]))
    return circuit.unitary(qubit_order=q)

def test_no_two_qubit_gates_branch_s3_1(monkeypatch):
    """Covers branch 135->149: len(two_qubit_gates) == 0.

    We monkeypatch _recursive_decomposition to yield only non-MatrixGate
    operations, so the two_qubit_gates list is empty and the final
    `if len(two_qubit_gates) > 0:` block is skipped.
    """
    qubits = cirq.LineQubit.range(3)
    u = _make_3q_unitary()

    def fake_recursive_decomposition(qubits, u):
        yield cirq.CNOT(qubits[0], qubits[1])
        yield cirq.X(qubits[2])
    monkeypatch.setattr(qsd_module, '_recursive_decomposition', fake_recursive_decomposition)
    ops = list(quantum_shannon_decomposition(qubits, u))
    assert len(ops) == 2
    assert all((isinstance(op.gate, (cirq.CNotPowGate, cirq.XPowGate)) for op in ops))

def test_loop_global_phase_zero_branch_s3_2(monkeypatch):
    """Covers branch 129->132: in the loop, global_phase is ~0 so the
    `if not np.isclose(...)` is False and we skip appending the global phase.

    We monkeypatch _recursive_decomposition to yield two MatrixGate ops
    (so the loop runs at least once), and monkeypatch
    _global_phase_difference to return 0.
    """
    qubits = cirq.LineQubit.range(3)
    u = _make_3q_unitary()
    m1 = cirq.unitary(cirq.MatrixGate(cirq.unitary(cirq.CNOT)))
    m2 = cirq.unitary(cirq.MatrixGate(cirq.unitary(cirq.CZ)))

    def fake_recursive_decomposition(qubits, u):
        yield cirq.MatrixGate(m1).on(qubits[-2], qubits[-1])
        yield cirq.MatrixGate(m2).on(qubits[-2], qubits[-1])

    def fake_global_phase_difference(u, ops):
        return 0.0
    monkeypatch.setattr(qsd_module, '_recursive_decomposition', fake_recursive_decomposition)
    monkeypatch.setattr(qsd_module, '_global_phase_difference', fake_global_phase_difference)
    ops = list(quantum_shannon_decomposition(qubits, u))
    assert not any((isinstance(op.gate, cirq.GlobalPhaseGate) for op in ops))
    assert len(ops) > 0

def test_final_global_phase_zero_branch_s3_3(monkeypatch):
    """Covers branch 145->147: in the final block, global_phase is ~0 so the
    `if not np.isclose(...)` is False and we skip appending the global phase.

    We monkeypatch _recursive_decomposition to yield exactly one MatrixGate
    (so the loop does not run, but len(two_qubit_gates) > 0), and
    monkeypatch _global_phase_difference to return 0.
    """
    qubits = cirq.LineQubit.range(3)
    u = _make_3q_unitary()
    m1 = cirq.unitary(cirq.MatrixGate(cirq.unitary(cirq.CNOT)))

    def fake_recursive_decomposition(qubits, u):
        yield cirq.MatrixGate(m1).on(qubits[-2], qubits[-1])

    def fake_global_phase_difference(u, ops):
        return 0.0
    monkeypatch.setattr(qsd_module, '_recursive_decomposition', fake_recursive_decomposition)
    monkeypatch.setattr(qsd_module, '_global_phase_difference', fake_global_phase_difference)
    ops = list(quantum_shannon_decomposition(qubits, u))
    assert not any((isinstance(op.gate, cirq.GlobalPhaseGate) for op in ops))
    assert len(ops) > 0

def test_loop_global_phase_nonzero_branch_s3_4(monkeypatch):
    """Companion test: in the loop, global_phase is nonzero so the global
    phase operation IS appended (the True side of branch 129)."""
    qubits = cirq.LineQubit.range(3)
    u = _make_3q_unitary()
    m1 = cirq.unitary(cirq.MatrixGate(cirq.unitary(cirq.CNOT)))
    m2 = cirq.unitary(cirq.MatrixGate(cirq.unitary(cirq.CZ)))

    def fake_recursive_decomposition(qubits, u):
        yield cirq.MatrixGate(m1).on(qubits[-2], qubits[-1])
        yield cirq.MatrixGate(m2).on(qubits[-2], qubits[-1])

    def fake_global_phase_difference(u, ops):
        return 0.5
    monkeypatch.setattr(qsd_module, '_recursive_decomposition', fake_recursive_decomposition)
    monkeypatch.setattr(qsd_module, '_global_phase_difference', fake_global_phase_difference)
    ops = list(quantum_shannon_decomposition(qubits, u))
    assert any((isinstance(op.gate, cirq.GlobalPhaseGate) for op in ops))

def test_final_global_phase_nonzero_branch_s3_5(monkeypatch):
    """Companion test: in the final block, global_phase is nonzero so the
    global phase operation IS appended (the True side of branch 145)."""
    qubits = cirq.LineQubit.range(3)
    u = _make_3q_unitary()
    m1 = cirq.unitary(cirq.MatrixGate(cirq.unitary(cirq.CNOT)))

    def fake_recursive_decomposition(qubits, u):
        yield cirq.MatrixGate(m1).on(qubits[-2], qubits[-1])

    def fake_global_phase_difference(u, ops):
        return 0.5
    monkeypatch.setattr(qsd_module, '_recursive_decomposition', fake_recursive_decomposition)
    monkeypatch.setattr(qsd_module, '_global_phase_difference', fake_global_phase_difference)
    ops = list(quantum_shannon_decomposition(qubits, u))
    assert any((isinstance(op.gate, cirq.GlobalPhaseGate) for op in ops))
