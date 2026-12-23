# === Segment 0 ===
import importlib
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.simulate import simulate
simulate_module = importlib.import_module('pennylane.devices.qubit.simulate')

def test_simulate_no_mcm_state_cache_and_measure_s0_1():
    """Covers lines 324-328, 358-364 (no MCM path, state_cache set)."""
    circuit = qml.tape.QuantumScript([qml.RX(1.2, wires=0)], [qml.expval(qml.Z(0)), qml.probs(wires=(0, 1))])
    state_cache = {}
    result = simulate(circuit, state_cache=state_cache)
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert np.allclose(result[0], np.cos(1.2))
    assert np.allclose(result[1], [np.cos(0.6) ** 2, 0.0, np.sin(0.6) ** 2, 0.0])
    assert circuit.hash in state_cache
    assert state_cache[circuit.hash].shape == (2, 2)

def test_simulate_no_mcm_no_state_cache_s0_2():
    """Covers lines 324-328, 358-364 with state_cache=None."""
    circuit = qml.tape.QuantumScript([qml.RX(0.5, wires=0)], [qml.expval(qml.Z(0))])
    result = simulate(circuit)
    assert np.allclose(result, np.cos(0.5))

def test_simulate_mcm_tree_traversal_s0_3(monkeypatch):
    """Covers lines 328-331 (tree-traversal branch)."""
    calls = {}

    def fake_tree_mcm(circuit, prng_key=None, debugger=None, **kwargs):
        calls['circuit'] = circuit
        calls['prng_key'] = prng_key
        calls['debugger'] = debugger
        calls['kwargs'] = kwargs
        return 'tree-result'
    monkeypatch.setattr(simulate_module, 'simulate_tree_mcm', fake_tree_mcm)
    circuit = qml.tape.QuantumScript([qml.Hadamard(0), qml.measurements.MidMeasureMP(qml.wires.Wires(0))], [qml.expval(qml.Z(0))], shots=10)
    result = simulate(circuit, mcm_method='tree-traversal', prng_key=None)
    assert result == 'tree-result'
    assert calls['prng_key'] is None
    assert calls['kwargs'].get('mcm_method') == 'tree-traversal'

def test_simulate_mcm_one_shot_non_jax_s0_4(monkeypatch):
    """Covers lines 335-356 (one-shot loop, non-jax branch)."""
    calls = []

    def fake_one_shot(circuit, debugger=None, **kwargs):
        calls.append((circuit, kwargs))
        return 0.5
    monkeypatch.setattr(simulate_module, 'simulate_one_shot_native_mcm', fake_one_shot)
    circuit = qml.tape.QuantumScript([qml.Hadamard(0), qml.measurements.MidMeasureMP(qml.wires.Wires(0))], [qml.expval(qml.Z(0))], shots=4)
    result = simulate(circuit)
    assert result == (0.5, 0.5, 0.5, 0.5)
    assert len(calls) == 4
    for circ, kwargs in calls:
        assert circ.shots.total_shots == 1
        assert kwargs.get('prng_key') is None

def test_simulate_mcm_one_shot_jax_branch_s0_5(monkeypatch):
    """Covers lines 338-348 (jax vmap branch)."""
    jax = pytest.importorskip('jax')
    jax_random = pytest.importorskip('jax.random')
    calls = []

    def fake_one_shot(circuit, debugger=None, **kwargs):
        calls.append(kwargs.get('prng_key'))
        return 0.25
    monkeypatch.setattr(simulate_module, 'simulate_one_shot_native_mcm', fake_one_shot)
    x = jax.numpy.array(0.3)
    circuit = qml.tape.QuantumScript([qml.RX(x, wires=0), qml.measurements.MidMeasureMP(qml.wires.Wires(0))], [qml.expval(qml.Z(0))], shots=3)
    assert qml.math.get_deep_interface(circuit.data) == 'jax'
    prng_key = jax_random.PRNGKey(123)
    result = simulate(circuit, prng_key=prng_key)
    assert isinstance(result, tuple)
    assert len(result) == 3
    assert all((np.allclose(r, 0.25) for r in result))
    assert len(calls) == 3

# === Segment 1 ===
import pytest
import pennylane as qml
from pennylane.measurements import ExpectationMP, VarianceMP
from pennylane.devices.qubit.simulate import variance_transform

def test_variance_transform_skip_when_no_variance_s1_1():
    """Test that variance_transform skips when there are no VarianceMP measurements."""
    ops = [qml.RX(0.5, wires=0)]
    measurements = [qml.expval(qml.Z(0))]
    tape = qml.tape.QuantumScript(ops, measurements)
    (new_tape,), post_processing = variance_transform(tape)
    assert new_tape is tape
    assert len(new_tape.measurements) == 1
    assert isinstance(new_tape.measurements[0], ExpectationMP)
    result = post_processing(([0.5],))
    assert result == [0.5]

def test_variance_transform_single_variance_s1_2():
    """Test variance_transform with a single variance measurement."""
    ops = [qml.RX(0.5, wires=0)]
    measurements = [qml.var(qml.Z(0))]
    tape = qml.tape.QuantumScript(ops, measurements)
    (new_tape,), post_processing = variance_transform(tape)
    assert len(new_tape.measurements) == 2
    assert isinstance(new_tape.measurements[0], ExpectationMP)
    assert isinstance(new_tape.measurements[1], ExpectationMP)
    result = post_processing(([0.8, 0.5],))
    assert result == pytest.approx(0.8 - 0.5 ** 2)

def test_variance_transform_multiple_measurements_s1_3():
    """Test variance_transform with mixed measurements including variance."""
    ops = [qml.RX(0.5, wires=0)]
    measurements = [qml.expval(qml.X(0)), qml.var(qml.Z(0))]
    tape = qml.tape.QuantumScript(ops, measurements)
    (new_tape,), post_processing = variance_transform(tape)
    assert len(new_tape.measurements) == 3
    assert isinstance(new_tape.measurements[0], ExpectationMP)
    assert isinstance(new_tape.measurements[1], ExpectationMP)
    assert isinstance(new_tape.measurements[2], ExpectationMP)
    result = post_processing(([0.3, 0.8, 0.5],))
    assert len(result) == 2
    assert result[0] == pytest.approx(0.3)
    assert result[1] == pytest.approx(0.8 - 0.5 ** 2)

def test_variance_transform_multiple_variances_s1_4():
    """Test variance_transform with multiple variance measurements."""
    ops = [qml.RX(0.5, wires=0), qml.RY(0.3, wires=1)]
    measurements = [qml.var(qml.Z(0)), qml.var(qml.Z(1))]
    tape = qml.tape.QuantumScript(ops, measurements)
    (new_tape,), post_processing = variance_transform(tape)
    assert len(new_tape.measurements) == 4
    result = post_processing(([0.8, 0.6, 0.5, 0.4],))
    assert len(result) == 2
    assert result[0] == pytest.approx(0.8 - 0.5 ** 2)
    assert result[1] == pytest.approx(0.6 - 0.4 ** 2)

def test_variance_transform_with_mv_s1_5():
    """Test variance_transform with a MeasurementValue (mv) in variance."""
    ops = [qml.RX(0.5, wires=0)]
    mv = qml.measurements.MeasurementValue([qml.Z(0)], lambda x: x[0])
    measurements = [qml.var(mv)]
    tape = qml.tape.QuantumScript(ops, measurements)
    (new_tape,), post_processing = variance_transform(tape)
    assert len(new_tape.measurements) == 2
    assert isinstance(new_tape.measurements[0], ExpectationMP)
    assert isinstance(new_tape.measurements[1], ExpectationMP)
    result = post_processing(([0.8, 0.5],))
    assert result == pytest.approx(0.8 - 0.5 ** 2)

def test_variance_transform_mixed_with_mv_s1_6():
    """Test variance_transform with mixed measurements including mv variance."""
    ops = [qml.RX(0.5, wires=0)]
    mv = qml.measurements.MeasurementValue([qml.Z(0)], lambda x: x[0])
    measurements = [qml.expval(qml.X(0)), qml.var(mv)]
    tape = qml.tape.QuantumScript(ops, measurements)
    (new_tape,), post_processing = variance_transform(tape)
    assert len(new_tape.measurements) == 3
    result = post_processing(([0.3, 0.8, 0.5],))
    assert len(result) == 2
    assert result[0] == pytest.approx(0.3)
    assert result[1] == pytest.approx(0.8 - 0.5 ** 2)

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.simulate import get_final_state

def test_get_final_state_with_state_prep_s2_1(monkeypatch):
    """Line 177: prep is set when the first op is a StatePrepBase."""
    tape = qml.tape.QuantumScript([qml.StatePrep(np.array([1.0, 0.0]), wires=[0]), qml.X(0)], [qml.expval(qml.Z(0))])
    state, is_batched = get_final_state(tape)
    assert is_batched is False
    assert np.allclose(state, np.array([0.0, 1.0]))

def test_get_final_state_with_mid_measure_s2_2(monkeypatch):
    """Line 189: MidMeasureMP triggers jax_random_split."""
    tape = qml.tape.QuantumScript([qml.Hadamard(0), qml.measurements.MidMeasureMP(wires=[0])], [qml.expval(qml.Z(0))])
    state, is_batched = get_final_state(tape, mid_measurements={})
    assert is_batched is False
    assert state.shape == (2,)

def test_get_final_state_with_projector_s2_3(monkeypatch):
    """Lines 201-205: Projector triggers postselection postprocess and updates shots."""
    tape = qml.tape.QuantumScript([qml.Hadamard(0), qml.Projector([0], wires=[0])], [qml.expval(qml.Z(0))], shots=10)
    state, is_batched = get_final_state(tape)
    assert is_batched is False
    assert np.allclose(state, np.array([1.0, 0.0]))
    assert tape.shots is not None
    assert not isinstance(tape.shots, int)

# === Segment 3 ===
import pytest
from pennylane.devices.qubit.simulate import TreeTraversalStack

def test_tree_traversal_stack_initialization_s3_1():
    stack = TreeTraversalStack(3)
    assert stack.counts == [None, None, None]
    assert stack.probs == [None, None, None]
    assert stack.results_0 == [None, None, None]
    assert stack.results_1 == [None, None, None]
    assert stack.states == [None, None, None]

def test_tree_traversal_stack_any_is_empty_s3_2():
    stack = TreeTraversalStack(2)
    assert stack.any_is_empty(0) is True
    assert stack.any_is_empty(1) is True
    stack.results_0[0] = 1
    assert stack.any_is_empty(0) is True
    stack.results_1[0] = 2
    assert stack.any_is_empty(0) is False
    stack.results_0[1] = 3
    assert stack.any_is_empty(1) is True
    stack.results_1[1] = 4
    assert stack.any_is_empty(1) is False

def test_tree_traversal_stack_is_full_s3_3():
    stack = TreeTraversalStack(2)
    assert stack.is_full(0) is False
    assert stack.is_full(1) is False
    stack.results_0[0] = 1
    assert stack.is_full(0) is False
    stack.results_1[0] = 2
    assert stack.is_full(0) is True
    stack.results_0[1] = 3
    assert stack.is_full(1) is False
    stack.results_1[1] = 4
    assert stack.is_full(1) is True

def test_tree_traversal_stack_prune_s3_4():
    stack = TreeTraversalStack(2)
    stack.counts[0] = 1
    stack.probs[0] = 0.5
    stack.results_0[0] = 10
    stack.results_1[0] = 20
    stack.states[0] = 'state'
    stack.counts[1] = 2
    stack.probs[1] = 0.25
    stack.results_0[1] = 30
    stack.results_1[1] = 40
    stack.states[1] = 'other_state'
    stack.prune(0)
    assert stack.counts[0] is None
    assert stack.probs[0] is None
    assert stack.results_0[0] is None
    assert stack.results_1[0] is None
    assert stack.states[0] is None
    assert stack.counts[1] == 2
    assert stack.probs[1] == 0.25
    assert stack.results_0[1] == 30
    assert stack.results_1[1] == 40
    assert stack.states[1] == 'other_state'

# === Segment 4 ===
import pytest
import pennylane as qml
from pennylane.devices.qubit.simulate import split_circuit_at_mcms
from pennylane.measurements import MidMeasureMP

def test_split_circuit_at_mcms_no_shots_single_mcm_s4_1():
    """Test split_circuit_at_mcms with no shots and a single mid-circuit measurement."""
    ops = [qml.Hadamard(0), MidMeasureMP(wires=0), qml.X(1)]
    measurements = [qml.expval(qml.Z(1))]
    circuit = qml.tape.QuantumScript(ops, measurements, shots=None)
    circuits = split_circuit_at_mcms(circuit)
    assert len(circuits) == 2
    assert circuits[0].operations == [qml.Hadamard(0)]
    assert len(circuits[0].measurements) == 1
    assert circuits[0].measurements[0].mv is None
    assert circuits[0].measurements[0].wires == qml.wires.Wires(0)
    assert circuits[0].shots == circuit.shots
    assert circuits[1].operations == [qml.X(1)]
    assert circuits[1].measurements == measurements
    assert circuits[1].shots == circuit.shots

def test_split_circuit_at_mcms_with_shots_single_mcm_s4_2():
    """Test split_circuit_at_mcms with shots and a single mid-circuit measurement."""
    ops = [qml.Hadamard(0), MidMeasureMP(wires=0), qml.X(1)]
    measurements = [qml.expval(qml.Z(1))]
    circuit = qml.tape.QuantumScript(ops, measurements, shots=100)
    circuits = split_circuit_at_mcms(circuit)
    assert len(circuits) == 2
    assert circuits[0].operations == [qml.Hadamard(0)]
    assert len(circuits[0].measurements) == 1
    assert circuits[0].measurements[0].mv is None
    assert circuits[0].measurements[0].wires == qml.wires.Wires(0)
    assert circuits[0].shots == circuit.shots
    assert circuits[1].operations == [qml.X(1)]
    assert circuits[1].measurements == measurements
    assert circuits[1].shots == circuit.shots

def test_split_circuit_at_mcms_multiple_mcms_s4_3():
    """Test split_circuit_at_mcms with multiple mid-circuit measurements."""
    ops = [qml.Hadamard(0), MidMeasureMP(wires=0), qml.X(1), MidMeasureMP(wires=1), qml.Y(2)]
    measurements = [qml.expval(qml.Z(2))]
    circuit = qml.tape.QuantumScript(ops, measurements, shots=None)
    circuits = split_circuit_at_mcms(circuit)
    assert len(circuits) == 3
    assert circuits[0].operations == [qml.Hadamard(0)]
    assert len(circuits[0].measurements) == 1
    assert circuits[0].measurements[0].wires == qml.wires.Wires(0)
    assert circuits[1].operations == [qml.X(1)]
    assert len(circuits[1].measurements) == 1
    assert circuits[1].measurements[0].wires == qml.wires.Wires(1)
    assert circuits[2].operations == [qml.Y(2)]
    assert circuits[2].measurements == measurements

def test_split_circuit_at_mcms_no_mcms_s4_4():
    """Test split_circuit_at_mcms with no mid-circuit measurements."""
    ops = [qml.Hadamard(0), qml.X(1)]
    measurements = [qml.expval(qml.Z(1))]
    circuit = qml.tape.QuantumScript(ops, measurements, shots=None)
    circuits = split_circuit_at_mcms(circuit)
    assert len(circuits) == 1
    assert circuits[0].operations == ops
    assert circuits[0].measurements == measurements
    assert circuits[0].shots == circuit.shots

def test_split_circuit_at_mcms_filters_mv_measurements_s4_5():
    """Test that measurements with mv (MeasurementValue) are filtered out of the last segment."""
    ops = [qml.Hadamard(0), MidMeasureMP(wires=0), qml.X(1)]
    mv_measurement = qml.expval(qml.measure(0))
    assert mv_measurement.mv is not None
    regular_measurement = qml.expval(qml.Z(1))
    assert regular_measurement.mv is None
    measurements = [mv_measurement, regular_measurement]
    circuit = qml.tape.QuantumScript(ops, measurements, shots=None)
    circuits = split_circuit_at_mcms(circuit)
    assert len(circuits) == 2
    assert circuits[1].measurements == [regular_measurement]
    assert all((m.mv is None for m in circuits[1].measurements))

def test_split_circuit_at_mcms_mcm_at_start_s4_6():
    """Test split_circuit_at_mcms when the MCM is the first operation."""
    ops = [MidMeasureMP(wires=0), qml.X(1)]
    measurements = [qml.expval(qml.Z(1))]
    circuit = qml.tape.QuantumScript(ops, measurements, shots=None)
    circuits = split_circuit_at_mcms(circuit)
    assert len(circuits) == 2
    assert circuits[0].operations == []
    assert len(circuits[0].measurements) == 1
    assert circuits[0].measurements[0].wires == qml.wires.Wires(0)
    assert circuits[1].operations == [qml.X(1)]
    assert circuits[1].measurements == measurements

def test_split_circuit_at_mcms_mcm_at_end_s4_7():
    """Test split_circuit_at_mcms when the MCM is the last operation."""
    ops = [qml.Hadamard(0), MidMeasureMP(wires=0)]
    measurements = [qml.expval(qml.Z(0))]
    circuit = qml.tape.QuantumScript(ops, measurements, shots=None)
    circuits = split_circuit_at_mcms(circuit)
    assert len(circuits) == 2
    assert circuits[0].operations == [qml.Hadamard(0)]
    assert len(circuits[0].measurements) == 1
    assert circuits[1].operations == []
    assert circuits[1].measurements == measurements

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.simulate import insert_mcms
from pennylane.measurements import MidMeasureMP, MeasurementValue

def test_insert_mcms_analytic_with_mcm_measurements_s5_1():
    """Execute lines 680-689: analytic mode with at least one MCM measurement."""
    mcm = MidMeasureMP(wires=0)
    mv = MeasurementValue([mcm], processing_fn=lambda v: v)
    mcm_mp = qml.measurements.ExpectationMP(obs=mv)
    expval_mp = qml.expval(qml.Z(0))
    circuit = qml.tape.QuantumScript([qml.Hadamard(0), mcm], [expval_mp, mcm_mp], shots=None)
    assert not circuit.shots
    assert any((m.mv is not None for m in circuit.measurements))
    results = [0.5]
    mid_measurements = {mcm: 1}
    out = insert_mcms(circuit, results, mid_measurements)
    assert isinstance(out, list)
    assert len(out) == 2
    assert out[0] == 0.5
    assert out[1] is not None

def test_insert_mcms_analytic_only_mcm_measurements_s5_2():
    """Execute lines 680-689 when all measurements are MCM-based (results list empty)."""
    mcm = MidMeasureMP(wires=0)
    mv = MeasurementValue([mcm], processing_fn=lambda v: v)
    mcm_mp = qml.measurements.ExpectationMP(obs=mv)
    circuit = qml.tape.QuantumScript([qml.Hadamard(0), mcm], [mcm_mp], shots=None)
    assert not circuit.shots
    assert all((m.mv is not None for m in circuit.measurements))
    results = []
    mid_measurements = {mcm: 0}
    out = insert_mcms(circuit, results, mid_measurements)
    assert isinstance(out, list)
    assert len(out) == 1
    assert out[0] is not None

def test_insert_mcms_returns_early_with_shots_s5_3():
    """Line 678-679: circuit with shots returns results unchanged."""
    mcm = MidMeasureMP(wires=0)
    mv = MeasurementValue([mcm], processing_fn=lambda v: v)
    mcm_mp = qml.measurements.ExpectationMP(obs=mv)
    circuit = qml.tape.QuantumScript([qml.Hadamard(0), mcm], [mcm_mp], shots=10)
    results = [np.array([0, 1, 0])]
    mid_measurements = {mcm: 1}
    out = insert_mcms(circuit, results, mid_measurements)
    assert out is results

def test_insert_mcms_returns_early_no_mcm_measurements_s5_4():
    """Line 678-679: circuit with no MCM measurements returns results unchanged."""
    circuit = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.Z(0))], shots=None)
    results = [0.0]
    mid_measurements = {}
    out = insert_mcms(circuit, results, mid_measurements)
    assert out is results
