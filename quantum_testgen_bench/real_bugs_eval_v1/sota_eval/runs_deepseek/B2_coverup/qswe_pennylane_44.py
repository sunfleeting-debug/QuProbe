# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math, ops
from pennylane.devices.qubit.apply_operation import apply_operation
from pennylane.ops import MidMeasure

def _make_state():
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = 1.0
    return state

def test_apply_mid_measure_basic_numpy_s0_1():
    """Covers the main path: numpy interface, no rng, no prng_key, reset=False."""
    state = _make_state()
    op = MidMeasure(wires=0)
    mid_measurements = {}
    out = apply_operation(op, state, mid_measurements=mid_measurements)
    assert op in mid_measurements
    sample = mid_measurements[op]
    assert sample in (0, 1)
    assert np.isclose(np.linalg.norm(out), 1.0)
    assert out.shape == state.shape

def test_apply_mid_measure_reset_true_s0_2():
    """Covers the reset branch (element = op.reset and sample == 1)."""
    state = _make_state()
    op = MidMeasure(wires=0, reset=True)
    mid_measurements = {}
    out = apply_operation(op, state, mid_measurements=mid_measurements)
    assert op in mid_measurements
    assert np.isclose(np.linalg.norm(out), 1.0)
    assert out.shape == state.shape

def test_apply_mid_measure_batched_raises_s0_3():
    """Covers the is_state_batched ValueError branch."""
    state = np.zeros((2, 2, 2), dtype=complex)
    state[0, 0, 0] = 1.0
    op = MidMeasure(wires=0)
    mid_measurements = {}
    with pytest.raises(ValueError, match='MidMeasure cannot be applied to batched states.'):
        apply_operation(op, state, is_state_batched=True, mid_measurements=mid_measurements)

def test_apply_mid_measure_with_rng_s0_4():
    """Covers the rng branch (binomial_fn = rng.binomial)."""
    state = _make_state()
    op = MidMeasure(wires=0)
    mid_measurements = {}
    rng = np.random.default_rng(1234)
    out = apply_operation(op, state, mid_measurements=mid_measurements, rng=rng)
    assert op in mid_measurements
    assert np.isclose(np.linalg.norm(out), 1.0)

def test_apply_mid_measure_norm_greater_than_one_raises_s0_5():
    """Covers the ValueError branch when norm > 1 + eps."""
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = 2.0
    op = MidMeasure(wires=0)
    mid_measurements = {}
    with pytest.raises(ValueError, match='probabilities greater than 1'):
        apply_operation(op, state, mid_measurements=mid_measurements)

def test_apply_mid_measure_norm_slightly_greater_than_one_renormalizes_s0_6():
    """Covers the branch where norm > 1 but within eps tolerance (prob0 renormalized)."""
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = 1.0 + 1e-16
    op = MidMeasure(wires=0)
    mid_measurements = {}
    out = apply_operation(op, state, mid_measurements=mid_measurements)
    assert op in mid_measurements
    assert np.isclose(np.linalg.norm(out), 1.0)

def test_apply_mid_measure_prng_key_jax_s0_7():
    """Covers the prng_key branch using jax.random.binomial."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    state = jnp.zeros((2, 2), dtype=jnp.complex64)
    state = state.at[0, 0].set(1.0)
    op = MidMeasure(wires=0)
    mid_measurements = {}
    prng_key = jax.random.PRNGKey(0)
    out = apply_operation(op, state, mid_measurements=mid_measurements, prng_key=prng_key)
    assert op in mid_measurements
    assert np.isclose(float(jnp.linalg.norm(out)), 1.0)

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation

def test_apply_phaseshift_basic_s1_1():
    """Test basic PhaseShift application without batching."""
    state = np.array([1.0, 0.0], dtype=complex)
    op = qml.PhaseShift(0.5, wires=0)
    result = apply_operation(op, state)
    expected = np.array([1.0, 0.0], dtype=complex)
    assert np.allclose(result, expected)

def test_apply_phaseshift_basic_nonzero_state1_s1_2():
    """Test PhaseShift application with nonzero state1 component."""
    state = np.array([0.0, 1.0], dtype=complex)
    op = qml.PhaseShift(0.5, wires=0)
    result = apply_operation(op, state)
    expected = np.array([0.0, np.exp(1j * 0.5)], dtype=complex)
    assert np.allclose(result, expected)

def test_apply_phaseshift_batched_params_not_state_batched_s1_3():
    """Test PhaseShift with batched parameters and non-batched state."""
    state = np.array([1.0, 0.0], dtype=complex)
    params = np.array([0.1, 0.2, 0.3])
    op = qml.PhaseShift(params, wires=0)
    assert op.batch_size == 3
    result = apply_operation(op, state)
    assert result.shape == (3, 2)
    expected = np.zeros((3, 2), dtype=complex)
    expected[:, 0] = 1.0
    assert np.allclose(result, expected)

def test_apply_phaseshift_batched_params_not_state_batched_nonzero_s1_4():
    """Test PhaseShift with batched params, non-batched state, nonzero state1."""
    state = np.array([0.0, 1.0], dtype=complex)
    params = np.array([0.1, 0.2, 0.3])
    op = qml.PhaseShift(params, wires=0)
    assert op.batch_size == 3
    result = apply_operation(op, state)
    assert result.shape == (3, 2)
    expected = np.zeros((3, 2), dtype=complex)
    expected[:, 1] = np.exp(1j * params)
    assert np.allclose(result, expected)

def test_apply_phaseshift_batched_params_state_batched_s1_5():
    """Test PhaseShift with batched parameters and batched state."""
    state = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]], dtype=complex)
    params = np.array([0.1, 0.2, 0.3])
    op = qml.PhaseShift(params, wires=0)
    assert op.batch_size == 3
    result = apply_operation(op, state, is_state_batched=True)
    assert result.shape == (3, 2)
    expected = np.zeros((3, 2), dtype=complex)
    expected[0, 0] = 1.0
    expected[1, 1] = np.exp(1j * 0.2)
    expected[2, 0] = 1.0
    assert np.allclose(result, expected)

def test_apply_phaseshift_batched_params_state_batched_nonzero_s1_6():
    """Test PhaseShift with batched params, batched state, all nonzero state1."""
    state = np.array([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=complex)
    params = np.array([0.1, 0.2, 0.3])
    op = qml.PhaseShift(params, wires=0)
    assert op.batch_size == 3
    result = apply_operation(op, state, is_state_batched=True)
    assert result.shape == (3, 2)
    expected = np.zeros((3, 2), dtype=complex)
    expected[:, 1] = np.exp(1j * params)
    assert np.allclose(result, expected)

def test_apply_phaseshift_batched_params_torch_interface_s1_7(monkeypatch):
    """Test PhaseShift with batched params and torch interface."""
    torch = pytest.importorskip('torch')
    state = torch.tensor([1.0, 0.0], dtype=torch.complex128)
    params = torch.tensor([0.1, 0.2, 0.3])
    op = qml.PhaseShift(params, wires=0)
    assert op.batch_size == 3
    result = apply_operation(op, state)
    assert result.shape == (3, 2)
    expected = torch.zeros((3, 2), dtype=torch.complex128)
    expected[:, 0] = 1.0
    assert torch.allclose(result, expected)

def test_apply_phaseshift_batched_params_torch_interface_state_batched_s1_8():
    """Test PhaseShift with batched params, torch interface, batched state."""
    torch = pytest.importorskip('torch')
    state = torch.tensor([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], dtype=torch.complex128)
    params = torch.tensor([0.1, 0.2, 0.3])
    op = qml.PhaseShift(params, wires=0)
    assert op.batch_size == 3
    result = apply_operation(op, state, is_state_batched=True)
    assert result.shape == (3, 2)
    expected = torch.zeros((3, 2), dtype=torch.complex128)
    expected[:, 1] = torch.exp(1j * params)
    assert torch.allclose(result, expected)

def test_apply_phaseshift_multiwire_state_s1_9():
    """Test PhaseShift on a multi-wire state."""
    state = np.zeros((2, 2), dtype=complex)
    state[0, 1] = 1.0
    op = qml.PhaseShift(0.5, wires=1)
    result = apply_operation(op, state)
    expected = np.zeros((2, 2), dtype=complex)
    expected[0, 1] = np.exp(1j * 0.5)
    assert np.allclose(result, expected)

def test_apply_phaseshift_multiwire_state_batched_params_s1_10():
    """Test PhaseShift on multi-wire state with batched params."""
    state = np.zeros((2, 2), dtype=complex)
    state[0, 1] = 1.0
    params = np.array([0.1, 0.2])
    op = qml.PhaseShift(params, wires=1)
    assert op.batch_size == 2
    result = apply_operation(op, state)
    assert result.shape == (2, 2, 2)
    expected = np.zeros((2, 2, 2), dtype=complex)
    expected[0, 0, 1] = np.exp(1j * 0.1)
    expected[1, 0, 1] = np.exp(1j * 0.2)
    assert np.allclose(result, expected)

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation_einsum

def test_apply_operation_einsum_tensorflow_interface_s2_1(monkeypatch):
    """Cover the tensorflow branch (lines 78-81) by faking the interface."""
    op = qml.PauliX(0)
    state = np.array([1.0, 0.0], dtype=complex)
    cast_calls = []

    def fake_cast_like(mat, like):
        cast_calls.append((mat, like))
        return np.asarray(mat, dtype=complex)
    monkeypatch.setattr(math, 'get_interface', lambda *args, **kwargs: 'tensorflow')
    monkeypatch.setattr(math, 'cast_like', fake_cast_like)
    out = apply_operation_einsum(op, state)
    assert len(cast_calls) == 1
    assert np.allclose(out, np.array([0.0, 1.0], dtype=complex))

def test_apply_operation_einsum_batched_matrix_sets_batch_size_s2_2(monkeypatch):
    """Cover lines 104-108: batched matrix with op.batch_size None."""
    op = qml.PauliX(0)
    assert op.batch_size is None
    batch_size = 3
    base_mat = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    batched_mat = np.stack([base_mat] * batch_size)
    monkeypatch.setattr(op, 'matrix', lambda *args, **kwargs: batched_mat)
    state = np.array([1.0, 0.0], dtype=complex)
    out = apply_operation_einsum(op, state)
    assert op._batch_size == batch_size
    assert out.shape == (batch_size, 2)
    expected = np.stack([np.array([0.0, 1.0], dtype=complex)] * batch_size)
    assert np.allclose(out, expected)

def test_apply_operation_einsum_batched_matrix_existing_batch_size_s2_3(monkeypatch):
    """Cover lines 104-106 with op.batch_size already set (skip line 108)."""
    op = qml.PauliX(0)
    op._batch_size = 2
    batch_size = 2
    base_mat = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    batched_mat = np.stack([base_mat] * batch_size)
    monkeypatch.setattr(op, 'matrix', lambda *args, **kwargs: batched_mat)
    state = np.array([1.0, 0.0], dtype=complex)
    out = apply_operation_einsum(op, state)
    assert op._batch_size == 2
    assert out.shape == (batch_size, 2)
    expected = np.stack([np.array([0.0, 1.0], dtype=complex)] * batch_size)
    assert np.allclose(out, expected)

def test_apply_operation_einsum_branch_94_to_97_s2_4(monkeypatch):
    """Cover branch 94->97: loop body executes zero times (no affected indices)."""
    op = qml.Identity(wires=[])
    state = np.array([1.0, 0.0], dtype=complex)
    monkeypatch.setattr(op, 'matrix', lambda *args, **kwargs: np.array([[1.0]], dtype=complex))
    out = apply_operation_einsum(op, state)
    assert np.allclose(out, state)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit import apply_operation as apply_op_module
from pennylane.devices.qubit.apply_operation import apply_operation_einsum

def test_apply_operation_einsum_tensorflow_interface_s3_1(monkeypatch):
    """Cover line 78 (tensorflow interface check) and lines 79-81."""
    op = qml.PauliX(0)
    state = np.array([1.0, 0.0], dtype=complex)
    cast_calls = []

    def fake_cast_like(mat, like):
        cast_calls.append((mat, like))
        return np.asarray(mat, dtype=complex)
    monkeypatch.setattr(math, 'get_interface', lambda *args, **kwargs: 'tensorflow')
    monkeypatch.setattr(math, 'cast_like', fake_cast_like)
    out = apply_operation_einsum(op, state)
    assert len(cast_calls) == 1
    assert np.allclose(out, np.array([0.0, 1.0], dtype=complex))

def test_apply_operation_einsum_branch_94_to_97_s3_2(monkeypatch):
    """Cover branch 94->97: loop body executes zero times (no affected indices)."""
    op = qml.Identity(wires=[])
    state = np.array([1.0, 0.0], dtype=complex)
    monkeypatch.setattr(op, 'matrix', lambda *args, **kwargs: np.array([[1.0]], dtype=complex))
    out = apply_operation_einsum(op, state)
    assert np.allclose(out, state)

def test_apply_operation_einsum_branch_107_to_109_s3_3(monkeypatch):
    """Cover branch 107->109: batched matrix but op.batch_size is not None."""
    op = qml.PauliX(0)
    op._batch_size = 2
    batch_size = 2
    base_mat = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    batched_mat = np.stack([base_mat] * batch_size)
    monkeypatch.setattr(op, 'matrix', lambda *args, **kwargs: batched_mat)
    state = np.array([1.0, 0.0], dtype=complex)
    out = apply_operation_einsum(op, state)
    assert op._batch_size == 2
    assert out.shape == (batch_size, 2)
    expected = np.stack([np.array([0.0, 1.0], dtype=complex)] * batch_size)
    assert np.allclose(out, expected)

def test_apply_operation_einsum_branch_94_to_97_via_identity_no_wires_s3_4(monkeypatch):
    """Alternative coverage of branch 94->97 using a custom operator with no wires."""
    op = qml.Identity(wires=[])
    state = np.array([1.0, 0.0], dtype=complex)
    assert len(op.wires) == 0
    monkeypatch.setattr(op, 'matrix', lambda *args, **kwargs: np.array([[1.0]], dtype=complex))
    out = apply_operation_einsum(op, state)
    assert np.allclose(out, state)

def test_apply_operation_einsum_branch_107_to_109_via_batched_op_s3_5(monkeypatch):
    """Cover branch 107->109 using a genuinely batched operator (batch_size set)."""
    op = qml.RX(np.array([0.1, 0.2]), wires=0)
    assert op.batch_size == 2
    state = np.array([1.0, 0.0], dtype=complex)
    out = apply_operation_einsum(op, state)
    assert out.shape == (2, 2)
    expected = np.stack([op.matrix()[i] @ state for i in range(2)])
    assert np.allclose(out, expected)

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.apply_operation import apply_operation

class _FakeDebugger:

    def __init__(self, active=True):
        self.active = active
        self.snapshots = {}

def _make_state_s4():
    state = np.zeros(2, dtype=complex)
    state[0] = 1.0
    return state

def test_apply_snapshot_inactive_debugger_returns_state_s4_1():
    state = _make_state_s4()
    op = qml.Snapshot(measurement=qml.expval(qml.Z(0)))
    debugger = _FakeDebugger(active=False)
    out = apply_operation(op, state, debugger=debugger)
    assert out is state
    assert debugger.snapshots == {}

def test_apply_snapshot_no_debugger_returns_state_s4_2():
    state = _make_state_s4()
    op = qml.Snapshot(measurement=qml.expval(qml.Z(0)))
    out = apply_operation(op, state, debugger=None)
    assert out is state

def test_apply_snapshot_no_shots_uses_measure_and_untagged_key_s4_3():
    state = _make_state_s4()
    op = qml.Snapshot(measurement=qml.expval(qml.Z(0)))
    debugger = _FakeDebugger(active=True)
    out = apply_operation(op, state, debugger=debugger)
    assert out is state
    assert 0 in debugger.snapshots
    assert np.isclose(debugger.snapshots[0], 1.0)

def test_apply_snapshot_workflow_shots_uses_tape_shots_s4_4(monkeypatch):
    state = _make_state_s4()
    op = qml.Snapshot(measurement=qml.expval(qml.Z(0)), shots='workflow')
    debugger = _FakeDebugger(active=True)
    called = {}

    def fake_measure_with_samples(measurements, st, shots, is_state_batched, rng, prng_key):
        called['shots'] = shots
        called['measurements'] = measurements
        return [0.5]
    monkeypatch.setattr(qml.devices.qubit, 'measure_with_samples', fake_measure_with_samples)
    out = apply_operation(op, state, debugger=debugger, tape_shots=qml.measurements.Shots(10))
    assert out is state
    assert called['shots'] == qml.measurements.Shots(10)
    assert debugger.snapshots[0] == 0.5

def test_apply_snapshot_explicit_shots_uses_measure_with_samples_s4_5(monkeypatch):
    state = _make_state_s4()
    op = qml.Snapshot(measurement=qml.expval(qml.Z(0)), shots=5)
    debugger = _FakeDebugger(active=True)
    called = {}

    def fake_measure_with_samples(measurements, st, shots, is_state_batched, rng, prng_key):
        called['shots'] = shots
        return [0.25]
    monkeypatch.setattr(qml.devices.qubit, 'measure_with_samples', fake_measure_with_samples)
    out = apply_operation(op, state, debugger=debugger)
    assert out is state
    assert called['shots'] == qml.measurements.Shots(5)
    assert debugger.snapshots[0] == 0.25

def test_apply_snapshot_tagged_first_and_second_and_list_append_s4_6():
    state = _make_state_s4()
    debugger = _FakeDebugger(active=True)
    op1 = qml.Snapshot(measurement=qml.expval(qml.Z(0)), tag='tag')
    op2 = qml.Snapshot(measurement=qml.expval(qml.Z(0)), tag='tag')
    op3 = qml.Snapshot(measurement=qml.expval(qml.Z(0)), tag='tag')
    apply_operation(op1, state, debugger=debugger)
    assert 'tag' in debugger.snapshots
    assert not isinstance(debugger.snapshots['tag'], list)
    assert np.isclose(debugger.snapshots['tag'], 1.0)
    apply_operation(op2, state, debugger=debugger)
    assert isinstance(debugger.snapshots['tag'], list)
    assert len(debugger.snapshots['tag']) == 2
    assert np.isclose(debugger.snapshots['tag'][0], 1.0)
    assert np.isclose(debugger.snapshots['tag'][1], 1.0)
    apply_operation(op3, state, debugger=debugger)
    assert isinstance(debugger.snapshots['tag'], list)
    assert len(debugger.snapshots['tag']) == 3
    assert all((np.isclose(v, 1.0) for v in debugger.snapshots['tag']))

def test_apply_snapshot_untagged_multiple_uses_len_key_s4_7():
    state = _make_state_s4()
    debugger = _FakeDebugger(active=True)
    op1 = qml.Snapshot(measurement=qml.expval(qml.Z(0)))
    op2 = qml.Snapshot(measurement=qml.expval(qml.Z(0)))
    apply_operation(op1, state, debugger=debugger)
    apply_operation(op2, state, debugger=debugger)
    assert set(debugger.snapshots.keys()) == {0, 1}
    assert np.isclose(debugger.snapshots[0], 1.0)
    assert np.isclose(debugger.snapshots[1], 1.0)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation

def _reference_mcx_state(num_wires, control_wires, control_values, target_wire):
    """Build the expected state after applying MultiControlledX to |0...0>."""
    state = np.zeros([2] * num_wires, dtype=complex)
    state[(0,) * num_wires] = 1.0
    if all((state_idx == val for state_idx, val in zip([0] * len(control_wires), control_values))):
        state[(0,) * target_wire + (1,) + (0,) * (num_wires - target_wire - 1)] = 1.0
        state[(0,) * num_wires] = 0.0
    return state

def test_multicontrolledx_large_num_wires_all_controls_one_s5_1():
    """Execute the custom kernel (>= 9 wires) with all control values True."""
    num_wires = 9
    control_wires = list(range(num_wires - 1))
    target_wire = num_wires - 1
    control_values = [True] * len(control_wires)
    op = qml.MultiControlledX(wires=control_wires + [target_wire], control_values=control_values)
    state = np.zeros([2] * num_wires, dtype=complex)
    state[(1,) * (num_wires - 1) + (0,)] = 1.0
    out = apply_operation(op, state)
    expected = np.zeros([2] * num_wires, dtype=complex)
    expected[(1,) * (num_wires - 1) + (1,)] = 1.0
    assert math.allclose(out, expected)

def test_multicontrolledx_large_num_wires_mixed_control_values_s5_2():
    """Execute the custom kernel with a mix of True/False control values,
    exercising the roll_axes branch (lines 560-562 and 594-595)."""
    num_wires = 9
    control_wires = list(range(num_wires - 1))
    target_wire = num_wires - 1
    control_values = [True, False, True, False, True, False, True, False]
    op = qml.MultiControlledX(wires=control_wires + [target_wire], control_values=control_values)
    state = np.zeros([2] * num_wires, dtype=complex)
    idx = tuple((int(v) for v in control_values)) + (0,)
    state[idx] = 1.0
    out = apply_operation(op, state)
    expected = np.zeros([2] * num_wires, dtype=complex)
    expected_idx = tuple((int(v) for v in control_values)) + (1,)
    expected[expected_idx] = 1.0
    assert math.allclose(out, expected)

def test_multicontrolledx_large_num_wires_all_controls_zero_s5_3():
    """Execute the custom kernel with all control values False (all axes rolled)."""
    num_wires = 9
    control_wires = list(range(num_wires - 1))
    target_wire = num_wires - 1
    control_values = [False] * len(control_wires)
    op = qml.MultiControlledX(wires=control_wires + [target_wire], control_values=control_values)
    state = np.zeros([2] * num_wires, dtype=complex)
    state[(0,) * num_wires] = 1.0
    out = apply_operation(op, state)
    expected = np.zeros([2] * num_wires, dtype=complex)
    expected[(0,) * (num_wires - 1) + (1,)] = 1.0
    assert math.allclose(out, expected)

def test_multicontrolledx_large_num_wires_batched_state_s5_4():
    """Execute the custom kernel with a batched state (is_state_batched=True)."""
    num_wires = 9
    control_wires = list(range(num_wires - 1))
    target_wire = num_wires - 1
    control_values = [True, False, True, False, True, False, True, False]
    op = qml.MultiControlledX(wires=control_wires + [target_wire], control_values=control_values)
    batch_size = 2
    state = np.zeros((batch_size,) + (2,) * num_wires, dtype=complex)
    idx = tuple((int(v) for v in control_values)) + (0,)
    state[(0,) + idx] = 1.0
    state[(1,) + idx] = 1.0
    out = apply_operation(op, state, is_state_batched=True)
    expected = np.zeros((batch_size,) + (2,) * num_wires, dtype=complex)
    expected_idx = tuple((int(v) for v in control_values)) + (1,)
    expected[(0,) + expected_idx] = 1.0
    expected[(1,) + expected_idx] = 1.0
    assert math.allclose(out, expected)

def test_multicontrolledx_large_num_wires_non_contiguous_wires_s5_5():
    """Execute the custom kernel when the operation wires are not the first
    wires of the state, exercising the transpose_axes construction."""
    num_wires = 10
    control_wires = list(range(1, 9))
    target_wire = 9
    control_values = [True, False, True, False, True, False, True, False]
    op = qml.MultiControlledX(wires=control_wires + [target_wire], control_values=control_values)
    state = np.zeros([2] * num_wires, dtype=complex)
    idx = (0,) + tuple((int(v) for v in control_values)) + (0,)
    state[idx] = 1.0
    out = apply_operation(op, state)
    expected = np.zeros([2] * num_wires, dtype=complex)
    expected_idx = (0,) + tuple((int(v) for v in control_values)) + (1,)
    expected[expected_idx] = 1.0
    assert math.allclose(out, expected)

def test_multicontrolledx_small_num_wires_uses_default_s5_6():
    """Sanity check: < 9 wires goes through the default path (line 557)."""
    num_wires = 4
    control_wires = [0, 1, 2]
    target_wire = 3
    control_values = [True, True, True]
    op = qml.MultiControlledX(wires=control_wires + [target_wire], control_values=control_values)
    state = np.zeros([2] * num_wires, dtype=complex)
    state[1, 1, 1, 0] = 1.0
    out = apply_operation(op, state)
    expected = np.zeros([2] * num_wires, dtype=complex)
    expected[1, 1, 1, 1] = 1.0
    assert math.allclose(out, expected)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.apply_operation import apply_operation
from pennylane.ops import Conditional

class _FakeMeasVal:
    """Minimal stand-in for a MeasurementValue with a concretize method."""

    def __init__(self, value):
        self._value = value

    def concretize(self, mid_measurements=None):
        return self._value

def test_apply_conditional_true_branch_s6_1():
    """Lines 291-323: non-jax interface, concretize returns True -> apply base op."""
    state = np.array([1.0, 0.0], dtype=complex)
    op = Conditional(_FakeMeasVal(True), qml.X(0))
    out = apply_operation(op, state)
    expected = np.array([0.0, 1.0], dtype=complex)
    assert np.allclose(out, expected)

def test_apply_conditional_false_branch_s6_2():
    """Lines 291-323: non-jax interface, concretize returns False -> return state unchanged."""
    state = np.array([1.0, 0.0], dtype=complex)
    op = Conditional(_FakeMeasVal(False), qml.X(0))
    out = apply_operation(op, state)
    assert np.allclose(out, state)

def test_apply_conditional_passes_execution_kwargs_s6_3():
    """Ensure mid_measurements/rng/prng_key kwargs are read and forwarded."""
    state = np.array([1.0, 0.0], dtype=complex)
    op = Conditional(_FakeMeasVal(True), qml.X(0))
    mid_measurements = {'m0': 1}
    rng = np.random.default_rng(123)
    prng_key = object()
    out = apply_operation(op, state, mid_measurements=mid_measurements, rng=rng, prng_key=prng_key)
    assert np.allclose(out, np.array([0.0, 1.0], dtype=complex))

def test_apply_conditional_jax_branch_s6_4(monkeypatch):
    """Lines 295-311: jax interface branch uses jax.lax.cond."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    state = jnp.array([1.0, 0.0], dtype=jnp.complex64)
    op = Conditional(_FakeMeasVal(True), qml.X(0))
    out = apply_operation(op, state)
    assert np.allclose(np.asarray(out), np.array([0.0, 1.0], dtype=complex))

def test_apply_conditional_jax_branch_false_s6_5():
    """Lines 295-311: jax interface branch with False predicate returns state."""
    jax = pytest.importorskip('jax')
    import jax.numpy as jnp
    state = jnp.array([1.0, 0.0], dtype=jnp.complex64)
    op = Conditional(_FakeMeasVal(False), qml.X(0))
    out = apply_operation(op, state)
    assert np.allclose(np.asarray(out), np.array([1.0, 0.0], dtype=complex))

# === Segment 7 ===
import importlib
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit import apply_operation

def test_apply_cnot_basic_s7_1():
    """Test the CNOT dispatch executes the slicing/roll/stack path."""
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = 1.0
    op = qml.CNOT(wires=[0, 1])
    out = apply_operation(op, state)
    expected = np.zeros((2, 2), dtype=complex)
    expected[0, 0] = 1.0
    assert np.allclose(out, expected)

def test_apply_cnot_flips_target_s7_2():
    """Test CNOT flips target when control is 1."""
    state = np.zeros((2, 2), dtype=complex)
    state[1, 0] = 1.0
    op = qml.CNOT(wires=[0, 1])
    out = apply_operation(op, state)
    expected = np.zeros((2, 2), dtype=complex)
    expected[1, 1] = 1.0
    assert np.allclose(out, expected)

def test_apply_cnot_target_less_than_control_s7_3():
    """Test CNOT where target wire index < control wire index (else branch of target_axes)."""
    state = np.zeros((2, 2), dtype=complex)
    state[0, 1] = 1.0
    op = qml.CNOT(wires=[1, 0])
    out = apply_operation(op, state)
    expected = np.zeros((2, 2), dtype=complex)
    expected[1, 1] = 1.0
    assert np.allclose(out, expected)

def test_apply_cnot_batched_state_s7_4():
    """Test CNOT with a batched state (is_state_batched=True)."""
    state = np.zeros((3, 2, 2), dtype=complex)
    state[0, 0, 0] = 1.0
    state[1, 1, 0] = 1.0
    state[2, 0, 1] = 1.0
    op = qml.CNOT(wires=[0, 1])
    out = apply_operation(op, state, is_state_batched=True)
    expected = np.zeros((3, 2, 2), dtype=complex)
    expected[0, 0, 0] = 1.0
    expected[1, 1, 1] = 1.0
    expected[2, 0, 1] = 1.0
    assert np.allclose(out, expected)

def test_apply_cnot_tensorflow_high_dim_branch_s7_5(monkeypatch):
    """Test the tensorflow high-dim branch calls apply_operation_tensordot."""
    state = np.zeros((2,) * 9, dtype=complex)
    state[(0,) * 9] = 1.0
    op = qml.CNOT(wires=[0, 1])
    monkeypatch.setattr(math, 'get_interface', lambda s: 'tensorflow')
    monkeypatch.setattr(math, 'ndim', lambda s: 9)
    called = {}

    def fake_tensordot(op_, state_, is_state_batched=False):
        called['op'] = op_
        called['state'] = state_
        called['is_state_batched'] = is_state_batched
        return state_
    module = importlib.import_module('pennylane.devices.qubit.apply_operation')
    monkeypatch.setattr(module, 'apply_operation_tensordot', fake_tensordot)
    out = apply_operation(op, state, is_state_batched=False)
    assert called['op'] is op
    assert called['state'] is state
    assert called['is_state_batched'] is False
    assert out is state

def test_apply_cnot_tensorflow_high_dim_branch_batched_s7_6(monkeypatch):
    """Test the tensorflow high-dim branch with is_state_batched=True."""
    state = np.zeros((2,) * 9, dtype=complex)
    state[(0,) * 9] = 1.0
    op = qml.CNOT(wires=[0, 1])
    monkeypatch.setattr(math, 'get_interface', lambda s: 'tensorflow')
    monkeypatch.setattr(math, 'ndim', lambda s: 9)
    called = {}

    def fake_tensordot(op_, state_, is_state_batched=False):
        called['is_state_batched'] = is_state_batched
        return state_
    module = importlib.import_module('pennylane.devices.qubit.apply_operation')
    monkeypatch.setattr(module, 'apply_operation_tensordot', fake_tensordot)
    out = apply_operation(op, state, is_state_batched=True)
    assert called['is_state_batched'] is True
    assert out is state
