# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_operation

def _make_dm(n):
    """Create a valid random-ish density matrix of dimension 2**n."""
    dim = 2 ** n
    rng = np.random.default_rng(42)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    rho = rho / np.trace(rho)
    return rho

def test_apply_density_matrix_full_system_unbatched_s0_1():
    """Covers lines 765-774 (full system, unbatched)."""
    dm = _make_dm(2)
    op = qml.QubitDensityMatrix(dm, wires=[0, 1])
    state = np.zeros((2, 2, 2, 2), dtype=complex)
    state[0, 0, 0, 0] = 1.0
    out = apply_operation(op, state, is_state_batched=False)
    assert math.shape(out) == (2, 2, 2, 2)
    assert np.allclose(math.reshape(out, (4, 4)), dm)

def test_apply_density_matrix_full_system_batched_s0_2():
    """Covers lines 767-774 (full system, batched broadcast)."""
    dm = _make_dm(1)
    op = qml.QubitDensityMatrix(dm, wires=[0])
    batch_size = 3
    state = np.zeros((batch_size, 2, 2), dtype=complex)
    for b in range(batch_size):
        state[b, 0, 0] = 1.0
    out = apply_operation(op, state, is_state_batched=True)
    assert math.shape(out) == (batch_size, 2, 2)
    for b in range(batch_size):
        assert np.allclose(math.reshape(out[b], (2, 2)), dm)

def test_apply_density_matrix_partial_unbatched_s0_3():
    """Covers lines 782-818 (partial system, unbatched)."""
    dm = _make_dm(1)
    op = qml.QubitDensityMatrix(dm, wires=[0])
    state = np.zeros((2, 2, 2, 2), dtype=complex)
    state[0, 0, 0, 0] = 1.0
    out = apply_operation(op, state, is_state_batched=False)
    assert math.shape(out) == (2, 2, 2, 2)
    assert np.isclose(np.trace(math.reshape(out, (4, 4))), 1.0)

def test_apply_density_matrix_partial_batched_s0_4():
    """Covers lines 782-818 (partial system, batched)."""
    dm = _make_dm(1)
    op = qml.QubitDensityMatrix(dm, wires=[0])
    batch_size = 2
    state = np.zeros((batch_size, 2, 2, 2, 2), dtype=complex)
    for b in range(batch_size):
        state[b, 0, 0, 0, 0] = 1.0
    out = apply_operation(op, state, is_state_batched=True)
    assert math.shape(out) == (batch_size, 2, 2, 2, 2)
    for b in range(batch_size):
        assert np.isclose(np.trace(math.reshape(out[b], (4, 4))), 1.0)

def test_apply_density_matrix_partial_three_wires_s0_5():
    """Covers partial update with 3 wires, op on middle wire."""
    dm = _make_dm(1)
    op = qml.QubitDensityMatrix(dm, wires=[1])
    state = np.zeros((2, 2, 2, 2, 2, 2), dtype=complex)
    state[0, 0, 0, 0, 0, 0] = 1.0
    out = apply_operation(op, state, is_state_batched=False)
    assert math.shape(out) == (2, 2, 2, 2, 2, 2)
    assert np.isclose(np.trace(math.reshape(out, (8, 8))), 1.0)

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_operation_tensordot, apply_operation_einsum, _get_num_wires

def test_apply_operation_tensordot_unitary_single_wire_s1_1():
    """Execute apply_operation_tensordot for a non-Channel op (unitary) on 1 wire."""
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = 1.0
    op = qml.PauliX(0)
    result = apply_operation_tensordot(op, state)
    expected = np.zeros((2, 2), dtype=complex)
    expected[1, 1] = 1.0
    assert np.allclose(result, expected)

def test_apply_operation_tensordot_unitary_multi_wire_s1_2():
    """Execute apply_operation_tensordot for a non-Channel op on multiple wires."""
    state = np.zeros((2, 2, 2, 2), dtype=complex)
    state[0, 0, 0, 0] = 1.0
    op = qml.CNOT(wires=[0, 1])
    result = apply_operation_tensordot(op, state)
    expected = np.zeros((2, 2, 2, 2), dtype=complex)
    expected[0, 0, 0, 0] = 1.0
    assert np.allclose(result, expected)

def test_apply_operation_tensordot_channel_single_wire_s1_3():
    """Execute apply_operation_tensordot for a Channel op (Kraus matrices)."""
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = 1.0
    op = qml.AmplitudeDamping(0.1, wires=0)
    result = apply_operation_tensordot(op, state)
    assert result.shape == (2, 2)
    assert np.allclose(np.trace(result), 1.0)
    assert np.allclose(result, result.conj().T)

def test_apply_operation_tensordot_channel_multi_wire_s1_4():
    """Execute apply_operation_tensordot for a multi-wire Channel op."""
    state = np.zeros((2, 2, 2, 2), dtype=complex)
    state[0, 0, 0, 0] = 1.0
    op = qml.DepolarizingChannel(0.1, wires=0)
    result = apply_operation_tensordot(op, state)
    assert result.shape == (2, 2, 2, 2)
    assert np.allclose(np.trace(result.reshape(4, 4)), 1.0)

def test_apply_operation_tensordot_batched_state_s1_5():
    """Execute apply_operation_tensordot with is_state_batched=True."""
    state = np.zeros((2, 2, 2), dtype=complex)
    state[0, 0, 0] = 1.0
    state[1, 1, 1] = 1.0
    op = qml.PauliX(0)
    result = apply_operation_tensordot(op, state, is_state_batched=True)
    expected = np.zeros((2, 2, 2), dtype=complex)
    expected[0, 1, 1] = 1.0
    expected[1, 0, 0] = 1.0
    assert np.allclose(result, expected)

def test_apply_operation_tensordot_matches_einsum_s1_6():
    """Verify tensordot result matches einsum result for a unitary op."""
    state = np.zeros((2, 2, 2, 2), dtype=complex)
    state[0, 0, 0, 0] = 1.0
    op = qml.CNOT(wires=[0, 1])
    result_td = apply_operation_tensordot(op, state)
    result_ei = apply_operation_einsum(op, state)
    assert np.allclose(result_td, result_ei)

def test_apply_operation_tensordot_channel_matches_einsum_s1_7():
    """Verify tensordot result matches einsum result for a Channel op."""
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = 1.0
    op = qml.AmplitudeDamping(0.2, wires=0)
    result_td = apply_operation_tensordot(op, state)
    result_ei = apply_operation_einsum(op, state)
    assert np.allclose(result_td, result_ei)

def test_get_num_wires_unbatched_s1_8():
    """Verify _get_num_wires for an unbatched density matrix."""
    state = np.zeros((2, 2, 2, 2), dtype=complex)
    assert _get_num_wires(state, is_state_batched=False) == 2

def test_get_num_wires_batched_s1_9():
    """Verify _get_num_wires for a batched density matrix."""
    state = np.zeros((3, 2, 2), dtype=complex)
    assert _get_num_wires(state, is_state_batched=True) == 1

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_operation_einsum

def test_apply_operation_einsum_batched_operator_s2_1():
    """Test that apply_operation_einsum handles a batched operator (batch_size is not None),
    executing the branch that prepends the batch dimension to kraus_shape."""
    op = qml.RX(np.array([0.1, 0.2, 0.3]), wires=0)
    assert op.batch_size == 3
    state = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    result = apply_operation_einsum(op, state)
    expected = []
    for angle in [0.1, 0.2, 0.3]:
        u = qml.matrix(qml.RX(angle, wires=0))
        expected.append(u @ state @ u.conj().T)
    expected = np.stack(expected)
    assert math.shape(result) == (3, 2, 2)
    assert np.allclose(result, expected)

def test_apply_operation_einsum_batched_operator_two_wires_s2_2():
    """Test batched operator on two wires to ensure the batch branch works with
    multiple channel wires."""
    op = qml.CNOT(wires=[0, 1])
    op = qml.IsingXX(np.array([0.1, 0.2]), wires=[0, 1])
    assert op.batch_size == 2
    state = np.zeros((2, 2, 2, 2), dtype=complex)
    state[0, 0, 0, 0] = 1.0
    result = apply_operation_einsum(op, state)
    expected = []
    for angle in [0.1, 0.2]:
        u = qml.matrix(qml.IsingXX(angle, wires=[0, 1]))
        u = u.reshape(2, 2, 2, 2)
        expected.append(np.einsum('abij,ijkl,cdkl->abcd', u, state, u.conj()))
    expected = np.stack(expected)
    assert math.shape(result) == (2, 2, 2, 2, 2)
    assert np.allclose(result, expected)

def test_apply_operation_einsum_batched_operator_batched_state_s2_3():
    """Test batched operator applied to a batched state (is_state_batched=True)."""
    op = qml.RX(np.array([0.1, 0.2, 0.3]), wires=0)
    assert op.batch_size == 3
    state = np.zeros((3, 2, 2), dtype=complex)
    state[:, 0, 0] = 1.0
    result = apply_operation_einsum(op, state, is_state_batched=True)
    expected = []
    for i, angle in enumerate([0.1, 0.2, 0.3]):
        u = qml.matrix(qml.RX(angle, wires=0))
        expected.append(u @ state[i] @ u.conj().T)
    expected = np.stack(expected)
    assert math.shape(result) == (3, 2, 2)
    assert np.allclose(result, expected)

def test_apply_operation_einsum_unbatched_operator_s2_4():
    """Sanity check: unbatched operator does not take the batch branch."""
    op = qml.RX(0.5, wires=0)
    assert op.batch_size is None
    state = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    result = apply_operation_einsum(op, state)
    u = qml.matrix(qml.RX(0.5, wires=0))
    expected = u @ state @ u.conj().T
    assert math.shape(result) == (2, 2)
    assert np.allclose(result, expected)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit_mixed.apply_operation import apply_operation

class _FakeDebugger:

    def __init__(self, active=True):
        self.active = active
        self.snapshots = {}

def _make_state():
    state = np.zeros((4, 4), dtype=complex)
    state[0, 0] = 1.0
    return state

def _make_snapshot(measurement=None, shots=None, tag=None):
    """Create a Snapshot op and force its hyperparameters to known values."""
    op = qml.Snapshot(measurement=measurement, shots=shots, tag=tag)
    op.hyperparameters['measurement'] = measurement
    op.hyperparameters['shots'] = shots
    return op

def test_snapshot_no_measurement_no_shots_no_tag_s3_1(monkeypatch):
    """Covers lines 690-717: debugger active, no measurement, no shots, no tag."""
    state = _make_state()
    debugger = _FakeDebugger(active=True)
    op = _make_snapshot()
    called = {}

    def fake_measure(measurement, st, is_state_batched):
        called['measurement'] = measurement
        called['state'] = st
        called['is_state_batched'] = is_state_batched
        return st.copy()
    monkeypatch.setattr(qml.devices.qubit_mixed, 'measure', fake_measure)
    result = apply_operation(op, state, debugger=debugger)
    assert result is state
    assert called['measurement'] is None
    assert called['state'] is state
    assert called['is_state_batched'] is False
    assert len(debugger.snapshots) == 1
    assert 0 in debugger.snapshots
    np.testing.assert_allclose(debugger.snapshots[0], state)

def test_snapshot_with_tag_s3_2(monkeypatch):
    """Covers line 712-713: tag branch."""
    state = _make_state()
    debugger = _FakeDebugger(active=True)
    op = _make_snapshot(tag='my_tag')

    def fake_measure(measurement, st, is_state_batched):
        return st.copy()
    monkeypatch.setattr(qml.devices.qubit_mixed, 'measure', fake_measure)
    result = apply_operation(op, state, debugger=debugger)
    assert result is state
    assert 'my_tag' in debugger.snapshots
    np.testing.assert_allclose(debugger.snapshots['my_tag'], state)

def test_snapshot_workflow_shots_s3_3(monkeypatch):
    """Covers line 694-695: shots == 'workflow' branch."""
    state = _make_state()
    debugger = _FakeDebugger(active=True)
    op = _make_snapshot(measurement=qml.expval(qml.PauliZ(0)), shots='workflow')
    called = {}

    def fake_measure_with_samples(measurements, st, shots, is_state_batched, rng, prng_key):
        called['shots'] = shots
        called['measurements'] = measurements
        return [np.array(0.5)]
    monkeypatch.setattr(qml.devices.qubit_mixed, 'measure_with_samples', fake_measure_with_samples)
    result = apply_operation(op, state, debugger=debugger, tape_shots=qml.measurements.Shots(100))
    assert result is state
    assert called['shots'] == qml.measurements.Shots(100)
    assert 0 in debugger.snapshots
    assert debugger.snapshots[0] == 0.5

def test_snapshot_explicit_shots_measurement_s3_4(monkeypatch):
    """Covers line 697 and 702-710: explicit shots with a measurement."""
    state = _make_state()
    debugger = _FakeDebugger(active=True)
    op = _make_snapshot(measurement=qml.expval(qml.PauliZ(0)), shots=50)
    called = {}

    def fake_measure_with_samples(measurements, st, shots, is_state_batched, rng, prng_key):
        called['shots'] = shots
        called['measurements'] = measurements
        return [np.array(0.25)]
    monkeypatch.setattr(qml.devices.qubit_mixed, 'measure_with_samples', fake_measure_with_samples)
    result = apply_operation(op, state, debugger=debugger)
    assert result is state
    assert called['shots'] == 50
    assert 0 in debugger.snapshots
    assert debugger.snapshots[0] == 0.25

def test_snapshot_state_mp_measurement_s3_5(monkeypatch):
    """Covers line 699-700: StateMP measurement branch."""
    state = _make_state()
    debugger = _FakeDebugger(active=True)
    op = _make_snapshot(measurement=qml.state(), shots=50)
    called = {}

    def fake_measure(measurement, st, is_state_batched):
        called['measurement'] = measurement
        return np.array([1.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(qml.devices.qubit_mixed, 'measure', fake_measure)
    result = apply_operation(op, state, debugger=debugger)
    assert result is state
    assert called['measurement'] is not None
    assert 0 in debugger.snapshots
    np.testing.assert_allclose(debugger.snapshots[0], np.array([1.0, 0.0, 0.0, 0.0]))

def test_snapshot_debugger_inactive_s3_6():
    """Covers the branch where debugger is inactive (no snapshot stored)."""
    state = _make_state()
    debugger = _FakeDebugger(active=False)
    op = _make_snapshot()
    result = apply_operation(op, state, debugger=debugger)
    assert result is state
    assert debugger.snapshots == {}

def test_snapshot_no_debugger_s3_7():
    """Covers the branch where debugger is None."""
    state = _make_state()
    op = _make_snapshot()
    result = apply_operation(op, state, debugger=None)
    assert result is state

# === Segment 4 ===
import importlib
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_operation

def _density_matrix_from_state(state):
    """Build a density matrix from a pure state vector."""
    state = np.asarray(state)
    return np.outer(state, np.conj(state))

def test_apply_pauliz_single_qubit_density_matrix_s4_1():
    """Test the PauliZ dispatch on a single-qubit density matrix (lines 423-439)."""
    state = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    op = qml.Z(0)
    result = apply_operation(op, state)
    expected = np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=complex)
    assert np.allclose(result, expected)
    assert result.shape == state.shape

def test_apply_pauliz_two_qubit_density_matrix_s4_2():
    """Test the PauliZ dispatch on a two-qubit density matrix."""
    plus = np.array([1.0, 1.0]) / np.sqrt(2)
    state = np.kron(plus, plus)
    dm = _density_matrix_from_state(state).reshape(2, 2, 2, 2)
    op = qml.Z(0)
    result = apply_operation(op, dm)
    z = np.array([[1.0, 0.0], [0.0, -1.0]])
    expected = np.kron(z, np.eye(2)) @ _density_matrix_from_state(state) @ np.kron(z, np.eye(2))
    expected = expected.reshape(2, 2, 2, 2)
    assert np.allclose(result, expected)
    assert result.shape == dm.shape

def test_apply_pauliz_two_qubit_second_wire_s4_3():
    """Test the PauliZ dispatch on the second wire of a two-qubit density matrix."""
    plus = np.array([1.0, 1.0]) / np.sqrt(2)
    state = np.kron(plus, plus)
    dm = _density_matrix_from_state(state).reshape(2, 2, 2, 2)
    op = qml.Z(1)
    result = apply_operation(op, dm)
    z = np.array([[1.0, 0.0], [0.0, -1.0]])
    expected = np.kron(np.eye(2), z) @ _density_matrix_from_state(state) @ np.kron(np.eye(2), z)
    expected = expected.reshape(2, 2, 2, 2)
    assert np.allclose(result, expected)
    assert result.shape == dm.shape

def test_apply_pauliz_batched_density_matrix_s4_4():
    """Test the PauliZ dispatch with a batched density matrix (is_state_batched=True)."""
    plus = np.array([1.0, 1.0]) / np.sqrt(2)
    dm = _density_matrix_from_state(plus)
    batched = np.stack([dm, dm])
    op = qml.Z(0)
    result = apply_operation(op, batched, is_state_batched=True)
    expected_single = np.array([[0.5, -0.5], [-0.5, 0.5]], dtype=complex)
    expected = np.stack([expected_single, expected_single])
    assert np.allclose(result, expected)
    assert result.shape == batched.shape

def test_apply_pauliz_batched_two_qubit_density_matrix_s4_5():
    """Test the PauliZ dispatch with a batched two-qubit density matrix."""
    plus = np.array([1.0, 1.0]) / np.sqrt(2)
    state = np.kron(plus, plus)
    dm = _density_matrix_from_state(state).reshape(2, 2, 2, 2)
    batched = np.stack([dm, dm])
    op = qml.Z(0)
    result = apply_operation(op, batched, is_state_batched=True)
    z = np.array([[1.0, 0.0], [0.0, -1.0]])
    expected_single = np.kron(z, np.eye(2)) @ _density_matrix_from_state(state) @ np.kron(z, np.eye(2))
    expected_single = expected_single.reshape(2, 2, 2, 2)
    expected = np.stack([expected_single, expected_single])
    assert np.allclose(result, expected)
    assert result.shape == batched.shape

def test_apply_pauliz_tensordot_branch_s4_6(monkeypatch):
    """Test the tensordot branch for PauliZ when ndim >= threshold and interface is tensorflow."""
    plus = np.array([1.0, 1.0]) / np.sqrt(2)
    state = np.kron(plus, plus)
    dm = _density_matrix_from_state(state).reshape(2, 2, 2, 2)
    module = importlib.import_module('pennylane.devices.qubit_mixed.apply_operation')
    monkeypatch.setattr(module, 'TENSORDOT_STATE_NDIM_PERF_THRESHOLD', 1)
    monkeypatch.setattr(module.math, 'get_interface', lambda x: 'tensorflow')
    called = {}

    def fake_tensordot(op, state, is_state_batched=False, **kwargs):
        called['op'] = op
        called['is_state_batched'] = is_state_batched
        return state
    monkeypatch.setattr(module, 'apply_operation_tensordot', fake_tensordot)
    op = qml.Z(0)
    result = apply_operation(op, dm)
    assert 'op' in called
    assert called['op'] is op
    assert called['is_state_batched'] is False
    assert np.allclose(result, dm)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_operation

def _density_matrix_from_state_s5(state):
    """Build a density matrix from a pure state vector."""
    state = np.asarray(state, dtype=complex)
    return np.outer(state, state.conj())

def test_apply_S_single_qubit_density_matrix_s5_1():
    """Execute the S dispatch for a single-qubit density matrix (lines 467-483)."""
    state = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    op = qml.S(0)
    result = apply_operation(op, state)
    expected_vec = np.array([1.0, 1j]) / np.sqrt(2)
    expected = np.outer(expected_vec, expected_vec.conj())
    assert math.shape(result) == math.shape(state)
    assert np.allclose(result, expected)

def test_apply_S_two_qubit_density_matrix_s5_2():
    """Execute the S dispatch for a two-qubit density matrix on wire 0 and wire 1."""
    vec = np.kron(np.array([1.0, 1.0]) / np.sqrt(2), np.array([1.0, 1.0]) / np.sqrt(2))
    state = _density_matrix_from_state_s5(vec).reshape(2, 2, 2, 2)
    result0 = apply_operation(qml.S(0), state)
    expected_vec0 = np.kron(np.array([1.0, 1j]) / np.sqrt(2), np.array([1.0, 1.0]) / np.sqrt(2))
    expected0 = _density_matrix_from_state_s5(expected_vec0).reshape(2, 2, 2, 2)
    assert math.shape(result0) == math.shape(state)
    assert np.allclose(result0, expected0)
    result1 = apply_operation(qml.S(1), state)
    expected_vec1 = np.kron(np.array([1.0, 1.0]) / np.sqrt(2), np.array([1.0, 1j]) / np.sqrt(2))
    expected1 = _density_matrix_from_state_s5(expected_vec1).reshape(2, 2, 2, 2)
    assert math.shape(result1) == math.shape(state)
    assert np.allclose(result1, expected1)

def test_apply_S_batched_density_matrix_s5_3():
    """Execute the S dispatch with is_state_batched=True."""
    state0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    state1 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    batched_state = np.stack([state0, state1])
    result = apply_operation(qml.S(0), batched_state, is_state_batched=True)
    expected0 = state0
    expected_vec1 = np.array([1.0, 1j]) / np.sqrt(2)
    expected1 = np.outer(expected_vec1, expected_vec1.conj())
    expected = np.stack([expected0, expected1])
    assert math.shape(result) == math.shape(batched_state)
    assert np.allclose(result, expected)

def test_apply_S_returns_correct_shape_and_unitary_s5_4():
    """Verify S applied to a density matrix matches U rho U^dagger."""
    rng = np.random.default_rng(42)
    vec = rng.normal(size=4) + 1j * rng.normal(size=4)
    vec = vec / np.linalg.norm(vec)
    state = _density_matrix_from_state_s5(vec).reshape(2, 2, 2, 2)
    result = apply_operation(qml.S(0), state)
    S = np.array([[1.0, 0.0], [0.0, 1j]])
    I = np.eye(2)
    U = np.kron(S, I)
    rho = _density_matrix_from_state_s5(vec)
    expected = (U @ rho @ U.conj().T).reshape(2, 2, 2, 2)
    assert math.shape(result) == math.shape(state)
    assert np.allclose(result, expected)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_symmetric_real_op, TENSORDOT_STATE_NDIM_PERF_THRESHOLD

def _make_dm_s6(num_wires):
    """Create a random density matrix of shape (2,)*2*num_wires."""
    rng = np.random.default_rng(1234)
    dim = 2 ** num_wires
    psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    psi = psi / np.linalg.norm(psi)
    dm = np.outer(psi, psi.conj())
    return dm.reshape([2] * (2 * num_wires))

def _reference_apply(op, state, is_state_batched=False):
    """Reference: apply op to density matrix via matrix multiplication."""
    num_wires = int((len(math.shape(state)) - is_state_batched) / 2)
    dim = 2 ** num_wires
    mat = qml.matrix(op, wire_order=list(range(num_wires)))
    if is_state_batched:
        batch = state.shape[0]
        state_mat = state.reshape(batch, dim, dim)
        out = mat @ state_mat @ mat.conj().T
        return out.reshape(state.shape)
    state_mat = state.reshape(dim, dim)
    out = mat @ state_mat @ mat.conj().T
    return out.reshape(state.shape)

def test_apply_symmetric_real_op_small_wires_uses_default_s6_1():
    """Lines 592-594: len(op.wires) < threshold -> default path."""
    num_wires = 3
    state = _make_dm_s6(num_wires)
    op = qml.CNOT(wires=[0, 1])
    assert len(op.wires) < TENSORDOT_STATE_NDIM_PERF_THRESHOLD
    out = apply_symmetric_real_op(op, state, is_state_batched=False)
    expected = _reference_apply(op, state, is_state_batched=False)
    assert math.allclose(out, expected)

def test_apply_symmetric_real_op_large_wires_uses_custom_kernel_s6_2():
    """Lines 592-600: len(op.wires) >= threshold -> custom kernel path."""
    num_wires = 10
    state = _make_dm_s6(num_wires)
    op = qml.MultiControlledX(wires=list(range(9)), control_values=[1] * 8, work_wires=None)
    assert len(op.wires) >= TENSORDOT_STATE_NDIM_PERF_THRESHOLD
    out = apply_symmetric_real_op(op, state, is_state_batched=False)
    expected = _reference_apply(op, state, is_state_batched=False)
    assert math.allclose(out, expected)

def test_apply_symmetric_real_op_large_wires_batched_s6_3():
    """Lines 592-600 with is_state_batched=True."""
    num_wires = 10
    batch_size = 2
    state = np.stack([_make_dm_s6(num_wires) for _ in range(batch_size)])
    op = qml.MultiControlledX(wires=list(range(9)), control_values=[1] * 8, work_wires=None)
    assert len(op.wires) >= TENSORDOT_STATE_NDIM_PERF_THRESHOLD
    out = apply_symmetric_real_op(op, state, is_state_batched=True)
    expected = _reference_apply(op, state, is_state_batched=True)
    assert math.allclose(out, expected)

def test_apply_symmetric_real_op_large_wires_swap_s6_4():
    """Lines 592-600 with a 9-wire MultiControlledX (>= threshold)."""
    num_wires = 10
    state = _make_dm_s6(num_wires)
    op = qml.MultiControlledX(wires=list(range(9)), control_values=[1] * 8, work_wires=None)
    assert len(op.wires) >= TENSORDOT_STATE_NDIM_PERF_THRESHOLD
    out = apply_symmetric_real_op(op, state, is_state_batched=False)
    expected = _reference_apply(op, state, is_state_batched=False)
    assert math.allclose(out, expected)
