# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.simulate import TreeTraversalStack, _FlexShots, _postselection_postprocess, get_final_state, measure_final_state, simulate, simulate_one_shot_native_mcm, split_circuit_at_mcms, prepend_state_prep, insert_mcms, get_measurement_dicts, branch_state, samples_to_counts, counts_to_probs, prune_mcm_samples, update_mcm_samples, variance_transform, measurement_with_no_shots, combine_measurements, combine_measurements_core

def test_tree_traversal_stack_init_and_queries_s0_1():
    stack = TreeTraversalStack(3)
    assert stack.counts == [None, None, None]
    assert stack.probs == [None, None, None]
    assert stack.results_0 == [None, None, None]
    assert stack.results_1 == [None, None, None]
    assert stack.states == [None, None, None]
    assert stack.any_is_empty(0) is True
    assert stack.is_full(0) is False
    stack.results_0[0] = 5
    assert stack.any_is_empty(0) is True
    assert stack.is_full(0) is False
    stack.results_1[0] = 7
    assert stack.any_is_empty(0) is False
    assert stack.is_full(0) is True

def test_tree_traversal_stack_prune_s0_2():
    stack = TreeTraversalStack(2)
    stack.counts[1] = {0: 3, 1: 4}
    stack.probs[1] = {0: 0.3, 1: 0.7}
    stack.results_0[1] = 'a'
    stack.results_1[1] = 'b'
    stack.states[1] = np.array([1.0, 0.0])
    stack.prune(1)
    assert stack.counts[1] is None
    assert stack.probs[1] is None
    assert stack.results_0[1] is None
    assert stack.results_1[1] is None
    assert stack.states[1] is None

def test_flex_shots_int_s0_3():
    s = _FlexShots(10)
    assert s.total_shots == 10
    assert s.shot_vector == (qml.measurements.ShotCopies(10, 1),)

def test_flex_shots_zero_s0_4():
    s = _FlexShots(0)
    assert s.total_shots == 0

def test_flex_shots_from_self_s0_5():
    s = _FlexShots(5)
    s2 = _FlexShots(s)
    assert s2.total_shots == 5

def test_flex_shots_from_list_s0_6():
    s = _FlexShots([3, 4])
    assert s.total_shots == 7

def test_postselection_postprocess_no_shots_normalizes_s0_7():
    state = np.array([0.0, 0.0, 0.0, 2.0])
    new_state, shots = _postselection_postprocess(state, False, None)
    assert np.allclose(new_state, [0.0, 0.0, 0.0, 1.0])
    assert shots is None

def test_postselection_postprocess_batched_raises_s0_8():
    state = np.zeros((2, 4))
    with pytest.raises(ValueError, match='Cannot postselect on circuits with broadcasting'):
        _postselection_postprocess(state, True, None)

def test_postselection_postprocess_zero_norm_s0_9():
    state = np.zeros(4)
    new_state, shots = _postselection_postprocess(state, False, None)
    assert shots is None

def test_get_final_state_with_state_prep_s0_10():
    prep = qml.StatePrep(np.array([0.0, 1.0]), wires=0)
    tape = qml.tape.QuantumScript([prep, qml.PauliX(0)], [qml.state()])
    state, batched = get_final_state(tape)
    assert batched is False
    assert np.allclose(state, [1.0, 0.0])

def test_get_final_state_batched_prep_s0_11():
    prep = qml.StatePrep(np.array([[1.0, 0.0], [0.0, 1.0]]), wires=0)
    tape = qml.tape.QuantumScript([prep], [qml.state()])
    state, batched = get_final_state(tape)
    assert batched is True
    assert state.shape == (2, 2)

def test_measure_final_state_analytic_single_s0_12():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])
    state = np.array([1, 1]) / np.sqrt(2)
    res = measure_final_state(tape, state, False)
    assert np.allclose(res, 0.0, atol=1e-08)

def test_measure_final_state_analytic_multiple_s0_13():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0)), qml.probs(wires=0)])
    state = np.array([1, 1]) / np.sqrt(2)
    res = measure_final_state(tape, state, False)
    assert isinstance(res, tuple)
    assert len(res) == 2
    assert np.allclose(res[0], 0.0, atol=1e-08)
    assert np.allclose(res[1], [0.5, 0.5])

def test_measure_final_state_mid_measurements_analytic_raises_s0_14():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])
    state = np.array([1, 1]) / np.sqrt(2)
    with pytest.raises(TypeError, match='Native mid-circuit measurements'):
        measure_final_state(tape, state, False, mid_measurements={})

def test_measure_final_state_finite_shots_s0_15():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))], shots=200)
    state = np.array([1, 1]) / np.sqrt(2)
    res = measure_final_state(tape, state, False, rng=42)
    assert -1.0 <= res <= 1.0

def test_measure_final_state_partitioned_shots_s0_16():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))], shots=[100, 100])
    state = np.array([1, 1]) / np.sqrt(2)
    res = measure_final_state(tape, state, False, rng=42)
    assert isinstance(res, tuple)
    assert len(res) == 2

def test_simulate_analytic_expval_s0_17():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])
    res = simulate(tape)
    assert np.allclose(res, 0.0, atol=1e-08)

def test_simulate_analytic_probs_s0_18():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.probs(wires=0)])
    res = simulate(tape)
    assert np.allclose(res, [0.5, 0.5])

def test_simulate_analytic_multiple_measurements_s0_19():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0)), qml.probs(wires=0)])
    res = simulate(tape)
    assert isinstance(res, tuple)
    assert np.allclose(res[0], 0.0, atol=1e-08)
    assert np.allclose(res[1], [0.5, 0.5])

def test_simulate_finite_shots_s0_20():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))], shots=500)
    res = simulate(tape, rng=42)
    assert -1.0 <= res <= 1.0

def test_simulate_state_cache_s0_21():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.state()])
    cache = {}
    simulate(tape, state_cache=cache)
    assert len(cache) == 1
    state = next(iter(cache.values()))
    assert np.allclose(state, [1, 1] / np.sqrt(2))

def test_simulate_does_not_mutate_original_tape_s0_22():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])
    original_ops = list(tape.operations)
    simulate(tape)
    assert list(tape.operations) == original_ops

def test_split_circuit_at_mcms_no_mcms_s0_23():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])
    circuits = split_circuit_at_mcms(tape)
    assert len(circuits) == 1

def test_prepend_state_prep_with_none_state_s0_24():
    tape = qml.tape.QuantumScript([qml.PauliX(0)], [qml.state()])
    new_tape = prepend_state_prep(tape, None, None, [0])
    assert isinstance(new_tape.operations[0], qml.operation.StatePrepBase)
    assert len(new_tape.operations) == 2

def test_prepend_state_prep_with_state_s0_25():
    tape = qml.tape.QuantumScript([qml.PauliX(0)], [qml.state()])
    state = np.array([1.0, 0.0])
    new_tape = prepend_state_prep(tape, state, None, [0])
    assert isinstance(new_tape.operations[0], qml.operation.StatePrepBase)
    assert np.allclose(new_tape.operations[0].parameters[0], state)

def test_prepend_state_prep_already_has_prep_s0_26():
    prep = qml.StatePrep(np.array([1.0, 0.0]), wires=0)
    tape = qml.tape.QuantumScript([prep, qml.PauliX(0)], [qml.state()])
    new_tape = prepend_state_prep(tape, None, None, [0])
    assert new_tape is tape

def test_insert_mcms_finite_shots_returns_unchanged_s0_27():
    tape = qml.tape.QuantumScript([qml.Hadamard(0), qml.measure(0)], [qml.expval(qml.PauliZ(0))], shots=10)
    results = (0.5,)
    out = insert_mcms(tape, results, {})
    assert out == results

def test_insert_mcms_no_mv_returns_unchanged_s0_28():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])
    results = (0.5,)
    out = insert_mcms(tape, results, {})
    assert out == results

def test_get_measurement_dicts_single_s0_29():
    stack = TreeTraversalStack(2)
    stack.probs[0] = {0: 0.3, 1: 0.7}
    stack.results_0[0] = 1.0
    stack.results_1[0] = -1.0
    measurements = [qml.expval(qml.PauliZ(0))]
    dicts = get_measurement_dicts(measurements, stack, 0)
    assert len(dicts) == 1
    assert dicts[0][0] == (0.3, 1.0)
    assert dicts[0][1] == (0.7, -1.0)

def test_get_measurement_dicts_multiple_s0_30():
    stack = TreeTraversalStack(2)
    stack.probs[0] = {0: 0.5, 1: 0.5}
    stack.results_0[0] = (1.0, 2.0)
    stack.results_1[0] = (3.0, 4.0)
    measurements = [qml.expval(qml.PauliZ(0)), qml.probs(wires=0)]
    dicts = get_measurement_dicts(measurements, stack, 0)
    assert len(dicts) == 2
    assert dicts[0][0] == (0.5, 1.0)
    assert dicts[1][1] == (0.5, 4.0)

def test_samples_to_counts_s0_31():
    samples = np.array([0, 1, 1, 0, 1])
    counts = samples_to_counts(samples)
    assert counts == {0: 2, 1: 3}

def test_samples_to_counts_all_zeros_s0_32():
    samples = np.zeros(4, dtype=int)
    counts = samples_to_counts(samples)
    assert counts == {0: 4, 1: 0}

def test_counts_to_probs_s0_33():
    counts = {0: 3, 1: 1}
    probs = counts_to_probs(counts)
    assert np.allclose(probs[0], 0.75)
    assert np.allclose(probs[1], 0.25)

def test_prune_mcm_samples_empty_s0_34():
    assert prune_mcm_samples({}) == {}

def test_prune_mcm_samples_all_none_s0_35():
    out = prune_mcm_samples({1: None, 2: None})
    assert out == {1: None, 2: None}

def test_update_mcm_samples_no_entry_s0_36():
    samples = np.array([0, 1, 1])
    mcm_samples = {}
    cumcounts = [0, 0]
    out_samples, out_cum = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    assert out_samples == {}
    assert out_cum == [0, 0]

def test_update_mcm_samples_none_entry_s0_37():
    samples = np.array([0, 1, 1])
    mcm_samples = {1: None}
    cumcounts = [0, 0]
    out_samples, out_cum = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    assert out_samples == {1: None}
    assert out_cum == [0, 0]

def test_update_mcm_samples_fills_s0_38():
    samples = np.array([0, 1, 1, 0])
    mcm_samples = {1: np.zeros(4, dtype=int)}
    cumcounts = [0, 0]
    out_samples, out_cum = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    assert np.array_equal(out_samples[1], np.array([0, 0, 1, 1]))
    assert out_cum[1] == 4

def test_variance_transform_no_variance_s0_39():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])
    (new_tape,), post = variance_transform(tape)
    assert new_tape is tape
    assert post((5.0,)) == 5.0

def test_variance_transform_with_variance_s0_40():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.var(qml.PauliZ(0))])
    (new_tape,), post = variance_transform(tape)
    assert len(new_tape.measurements) == 2
    assert isinstance(new_tape.measurements[0], qml.measurements.ExpectationMP)
    assert isinstance(new_tape.measurements[1], qml.measurements.ExpectationMP)
    result = post(((1.0, 0.5),))
    assert np.allclose(result, 1.0 - 0.25)

def test_measurement_with_no_shots_probs_s0_41():
    m = qml.probs(wires=[0, 1])
    out = measurement_with_no_shots(m)
    assert out.shape == (4,)
    assert np.all(np.isnan(out))

def test_measurement_with_no_shots_expval_s0_42():
    m = qml.expval(qml.PauliZ(0))
    out = measurement_with_no_shots(m)
    assert np.isnan(out)

def test_combine_measurements_core_counts_s0_43():
    m = qml.counts(wires=0)
    measures = {0: (0.5, {0: 3, 1: 1}), 1: (0.5, {0: 1, 1: 3})}
    out = combine_measurements_core(m, measures)
    assert out == {0: 4, 1: 4}

def test_combine_measurements_core_expval_s0_44():
    m = qml.expval(qml.PauliZ(0))
    measures = {0: (0.5, 1.0), 1: (0.5, -1.0)}
    out = combine_measurements_core(m, measures)
    assert np.allclose(out, 0.0)

def test_combine_measurements_core_probs_s0_45():
    m = qml.probs(wires=0)
    measures = {0: (0.5, np.array([1.0, 0.0])), 1: (0.5, np.array([0.0, 1.0]))}
    out = combine_measurements_core(m, measures)
    assert np.allclose(out, [0.5, 0.5])

def test_combine_measurements_core_sample_s0_46():
    m = qml.sample(wires=0)
    measures = {0: (0.5, np.array([0, 0])), 1: (0.5, np.array([1, 1]))}
    out = combine_measurements_core(m, measures)
    assert np.array_equal(out, np.array([0, 0, 1, 1]))

def test_combine_measurements_core_unsupported_s0_47():
    m = qml.var(qml.PauliZ(0))
    with pytest.raises(TypeError, match='does not support'):
        combine_measurements_core(m, {})

def test_combine_measurements_single_expval_s0_48():
    m = qml.expval(qml.PauliZ(0))
    results = [{0: (0.5, 1.0), 1: (0.5, -1.0)}]
    out = combine_measurements([m], results, {})
    assert np.allclose(out, 0.0)

def test_combine_measurements_multiple_s0_49():
    m1 = qml.expval(qml.PauliZ(0))
    m2 = qml.probs(wires=0)
    results = [{0: (0.5, 1.0), 1: (0.5, -1.0)}, {0: (0.5, np.array([1.0, 0.0])), 1: (0.5, np.array([0.0, 1.0]))}]
    out = combine_measurements([m1, m2], results, {})
    assert isinstance(out, tuple)
    assert np.allclose(out[0], 0.0)
    assert np.allclose(out[1], [0.5, 0.5])

def test_combine_measurements_empty_results_s0_50():
    m = qml.expval(qml.PauliZ(0))
    out = combine_measurements([m], [], {})
    assert np.isnan(out)

def test_combine_measurements_empty_branch_s0_51():
    m = qml.expval(qml.PauliZ(0))
    results = [{}]
    out = combine_measurements([m], results, {})
    assert np.isnan(out)

def test_simulate_three_qubit_ghz_s0_52():
    tape = qml.tape.QuantumScript([qml.Hadamard(0), qml.CNOT([0, 1]), qml.CNOT([1, 2])], [qml.probs(wires=[0, 1, 2])])
    res = simulate(tape)
    expected = np.zeros(8)
    expected[0] = 0.5
    expected[7] = 0.5
    assert np.allclose(res, expected)

def test_simulate_rotations_s0_53():
    tape = qml.tape.QuantumScript([qml.RX(np.pi / 2, 0)], [qml.expval(qml.PauliZ(0))])
    res = simulate(tape)
    assert np.allclose(res, 0.0, atol=1e-08)

def test_simulate_finite_shots_multiple_measurements_s0_54():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0)), qml.probs(wires=0)], shots=100)
    res = simulate(tape, rng=42)
    assert isinstance(res, tuple)
    assert len(res) == 2
    assert -1.0 <= res[0] <= 1.0
    assert np.allclose(np.sum(res[1]), 1.0)

def test_simulate_partitioned_shots_multiple_measurements_s0_55():
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0)), qml.probs(wires=0)], shots=[50, 50])
    res = simulate(tape, rng=42)
    assert isinstance(res, tuple)
    assert len(res) == 2
    for r in res:
        assert isinstance(r, tuple)
        assert len(r) == 2

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.simulate import get_final_state, simulate, simulate_one_shot_native_mcm

def test_get_final_state_basic_bell_s1_1():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    tape = qml.tape.QuantumScript(ops, [qml.state()])
    state, batched = get_final_state(tape)
    assert batched is False
    expected = np.array([1, 0, 0, 1]) / np.sqrt(2)
    assert np.allclose(state.reshape(-1), expected)

def test_simulate_mcm_tree_traversal_s1_2():
    m0 = qml.measure(0)
    tape = qml.tape.QuantumScript([qml.Hadamard(0), m0.measurements[0], qml.PauliX(1)], [qml.expval(qml.PauliZ(1))], shots=100)
    res = simulate(tape, mcm_method='tree-traversal', rng=42)
    assert -1.0 <= res <= 1.0

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.simulate import TreeTraversalStack, _FlexShots, get_final_state, measure_final_state, simulate, split_circuit_at_mcms, prepend_state_prep, insert_mcms, get_measurement_dicts, branch_state, samples_to_counts, counts_to_probs, prune_mcm_samples, update_mcm_samples, variance_transform, measurement_with_no_shots, combine_measurements, combine_measurements_core

def test_tree_traversal_stack_initial_state_s2_1():
    stack = TreeTraversalStack(3)
    for d in range(3):
        assert stack.any_is_empty(d) is True
        assert stack.is_full(d) is False

def test_tree_traversal_stack_prune_and_full_s2_2():
    stack = TreeTraversalStack(2)
    assert stack.prune(1) is None
    assert stack.any_is_empty(0) is True

def test_flex_shots_basic_s2_3():
    shots = _FlexShots(10)
    assert shots.total_shots == 10
    assert shots.has_partitioned_shots is False

def test_get_final_state_with_state_prep_s2_4():
    """StatePrep should be applied and is_state_batched False for non-batched prep."""
    prep = qml.StatePrep(np.array([1, 0], dtype=complex), wires=0)
    circuit = qml.tape.QuantumScript([prep, qml.PauliX(0)], [])
    state, is_batched = get_final_state(circuit)
    assert is_batched is False
    assert np.allclose(state, np.array([0, 1], dtype=complex))

def test_get_final_state_batched_prep_s2_5():
    """Batched StatePrep should set is_state_batched True."""
    batched = np.array([[1, 0], [0, 1]], dtype=complex)
    prep = qml.StatePrep(batched, wires=0)
    circuit = qml.tape.QuantumScript([prep], [])
    state, is_batched = get_final_state(circuit)
    assert is_batched is True
    assert state.shape == (2, 2)

def test_measure_final_state_expval_s2_6():
    circuit = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])
    state, is_batched = get_final_state(circuit)
    res = measure_final_state(circuit, state, is_batched)
    assert np.isclose(res, 0.0, atol=1e-08)

def test_measure_final_state_probs_s2_7():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.probs(wires=0)])
    state, is_batched = get_final_state(circuit)
    res = measure_final_state(circuit, state, is_batched)
    assert np.allclose(res, [0.0, 1.0])

def test_simulate_bell_expval_s2_8():
    circuit = qml.tape.QuantumScript([qml.Hadamard(0), qml.CNOT([0, 1])], [qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))])
    res = simulate(circuit)
    assert np.isclose(res, 1.0, atol=1e-08)

def test_simulate_multiple_measurements_s2_9():
    circuit = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0)), qml.probs(wires=0)])
    res = simulate(circuit)
    assert isinstance(res, tuple)
    assert np.isclose(res[0], 0.0, atol=1e-08)
    assert np.allclose(res[1], [0.5, 0.5])

def test_split_circuit_at_mcms_no_mcm_s2_10():
    circuit = qml.tape.QuantumScript([qml.Hadamard(0), qml.PauliX(1)], [])
    result = split_circuit_at_mcms(circuit)
    assert isinstance(result, list)
    assert len(result) == 1

def test_split_circuit_at_mcms_with_mcm_s2_11():
    m0 = qml.measure(0)
    circuit = qml.tape.QuantumScript([qml.Hadamard(0), m0, qml.PauliX(1)], [])
    result = split_circuit_at_mcms(circuit)
    assert isinstance(result, list)
    assert len(result) >= 1

def test_prepend_state_prep_with_state_s2_12():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [])
    state = np.array([1, 0], dtype=complex)
    new_circuit = prepend_state_prep(circuit, state, 'numpy', wires=[0])
    assert isinstance(new_circuit[0], qml.operation.StatePrepBase)
    assert len(new_circuit) == 2

def test_branch_state_projects_s2_13():
    state = np.array([1, 0, 0, 0], dtype=complex)
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires(0))
    new_state = branch_state(state, 0, mcm)
    assert np.isclose(np.sum(np.abs(new_state) ** 2), 1.0)

def test_samples_to_counts_basic_s2_14():
    samples = np.array([0, 1, 1, 0, 1])
    counts = samples_to_counts(samples)
    assert counts == {0: 2, 1: 3}

def test_counts_to_probs_basic_s2_15():
    counts = {0: 2, 1: 3}
    probs = counts_to_probs(counts)
    assert np.isclose(probs[0], 0.4)
    assert np.isclose(probs[1], 0.6)
    assert np.isclose(sum(probs.values()), 1.0)

def test_prune_mcm_samples_empty_s2_16():
    assert prune_mcm_samples({}) == {}

def test_prune_mcm_samples_all_none_s2_17():
    assert prune_mcm_samples({0: None, 1: None}) == {0: None, 1: None}

def test_update_mcm_samples_basic_s2_18():
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires(0))
    samples = {mcm: np.array([0, 1, 1, 0])}
    mcm_samples = {mcm: np.array([0, 1, 1, 0])}
    cumcounts = {0: 0, 1: 2}
    update_mcm_samples(samples, mcm_samples, 0, cumcounts)

def test_measurement_with_no_shots_expval_s2_19():
    m = qml.expval(qml.PauliZ(0))
    result = measurement_with_no_shots(m)
    assert result is None or np.isnan(result)

def test_measurement_with_no_shots_probs_s2_20():
    m = qml.probs(wires=0)
    result = measurement_with_no_shots(m)
    assert result is None or np.all(np.isnan(result))

def test_combine_measurements_empty_mcm_samples_s2_21():
    """need_mcm_samples True but mcm_samples empty -> measurement_with_no_shots (line 861)."""
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires(0))
    m = qml.expval(qml.PauliZ(0))
    m.mv = qml.measurements.MeasurementValue([mcm], lambda x: x)
    results = []
    mcm_samples = {mcm: np.array([])}
    combined = combine_measurements([m], results, mcm_samples)
    assert combined is None or np.isnan(combined)

def test_combine_measurements_with_mcm_samples_s2_22():
    """need_mcm_samples True and non-empty -> gather_mcm branch (lines 863-865)."""
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires(0))
    m = qml.expval(qml.PauliZ(0))
    m.mv = qml.measurements.MeasurementValue([mcm], lambda x: x)
    results = []
    mcm_samples = {mcm: np.array([0, 1, 1, 0])}
    combined = combine_measurements([m], results, mcm_samples)
    assert combined is not None

def test_combine_measurements_empty_results_s2_23():
    """Empty results -> measurement_with_no_shots branch (lines 866-869)."""
    m = qml.expval(qml.PauliZ(0))
    results = []
    mcm_samples = {}
    combined = combine_measurements([m], results, mcm_samples)
    assert combined is None or np.isnan(combined)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.simulate import prune_mcm_samples, get_final_state, simulate_one_shot_native_mcm, simulate
from pennylane.measurements import MidMeasureMP

def test_prune_mcm_samples_empty_dict_s3_1():
    """Empty dict returns unchanged."""
    result = prune_mcm_samples({})
    assert result == {}

def test_prune_mcm_samples_all_none_s3_2():
    """All-None values returns unchanged."""
    mcm_samples = {0: None, 1: None}
    result = prune_mcm_samples(mcm_samples)
    assert result is mcm_samples

def test_prune_mcm_samples_no_postselect_s3_3():
    """When no mcm has postselect, mask stays all True and all samples kept."""
    mcm0 = MidMeasureMP(wires=0)
    mcm1 = MidMeasureMP(wires=1)
    s0 = np.array([0, 1, 0, 1])
    s1 = np.array([1, 1, 0, 0])
    mcm_samples = {mcm0: s0, mcm1: s1}
    result = prune_mcm_samples(mcm_samples)
    assert set(result.keys()) == {mcm0, mcm1}
    np.testing.assert_array_equal(result[mcm0], s0)
    np.testing.assert_array_equal(result[mcm1], s1)

def test_prune_mcm_samples_with_postselect_s3_4():
    """Postselection filters samples across all mcms consistently."""
    mcm0 = MidMeasureMP(wires=0, postselect=1)
    mcm1 = MidMeasureMP(wires=1)
    s0 = np.array([0, 1, 1, 0, 1])
    s1 = np.array([0, 0, 1, 1, 1])
    mcm_samples = {mcm0: s0, mcm1: s1}
    result = prune_mcm_samples(mcm_samples)
    expected_mask = np.array([False, True, True, False, True])
    np.testing.assert_array_equal(result[mcm0], s0[expected_mask])
    np.testing.assert_array_equal(result[mcm1], s1[expected_mask])
    assert result[mcm0].shape == (3,)
    assert result[mcm1].shape == (3,)

def test_get_final_state_with_state_prep_s3_5():
    """StatePrep at start is applied and not re-applied in loop."""
    prep = qml.StatePrep(np.array([0, 1]), wires=0)
    ops = [prep, qml.PauliX(0)]
    circuit = qml.tape.QuantumScript(ops, [])
    state, is_batched = get_final_state(circuit)
    assert is_batched is False
    np.testing.assert_allclose(state, np.array([1, 0]), atol=1e-08)

def test_get_final_state_batched_prep_s3_6():
    """Batched state prep sets is_state_batched True."""
    prep = qml.StatePrep(np.array([[1, 0], [0, 1]]), wires=0)
    circuit = qml.tape.QuantumScript([prep], [])
    state, is_batched = get_final_state(circuit)
    assert is_batched is True
    assert state.shape == (2, 2)

def test_get_final_state_with_mid_measure_s3_7():
    """MidMeasureMP triggers jax_random_split branch (line 189)."""
    mcm = qml.measurements.MidMeasureMP(wires=0)
    ops = [qml.Hadamard(0), mcm]
    circuit = qml.tape.QuantumScript(ops, [])
    mid_measurements = {}
    state, is_batched = get_final_state(circuit, mid_measurements=mid_measurements, prng_key=None)
    assert is_batched is False
    assert state.shape == (2,)
    assert mcm in mid_measurements

def test_get_final_state_interface_kwarg_s3_8():
    """Passing interface kwarg exercises the interface branch."""
    ops = [qml.Hadamard(0)]
    circuit = qml.tape.QuantumScript(ops, [])
    state, is_batched = get_final_state(circuit, interface='numpy')
    assert is_batched is False
    np.testing.assert_allclose(np.abs(state) ** 2, [0.5, 0.5], atol=1e-08)

def test_simulate_one_shot_native_mcm_basic_s3_9():
    """One-shot native MCM simulation returns a valid sample."""
    mcm = qml.measurements.MidMeasureMP(wires=0)
    ops = [qml.Hadamard(0), mcm]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))], shots=1)
    result = simulate_one_shot_native_mcm(circuit)
    assert np.ndim(result) == 0 or np.size(result) == 1

def test_simulate_one_shot_native_mcm_with_prng_key_s3_10():
    """Passing prng_key exercises the pop branch (line 955)."""
    mcm = qml.measurements.MidMeasureMP(wires=0)
    ops = [qml.Hadamard(0), mcm]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))], shots=1)
    result = simulate_one_shot_native_mcm(circuit, prng_key=None)
    assert np.ndim(result) == 0 or np.size(result) == 1

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.simulate import TreeTraversalStack, _FlexShots, _postselection_postprocess, get_final_state, measure_final_state, simulate, split_circuit_at_mcms, prepend_state_prep, insert_mcms, get_measurement_dicts, branch_state, samples_to_counts, counts_to_probs, prune_mcm_samples, update_mcm_samples, variance_transform, measurement_with_no_shots, combine_measurements, combine_measurements_core

def test_fceg_r1_complex_phase_stateprep_matches_reference_s4_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ops = [qml.StatePrep(psi, wires=0), qml.RZ(0.37, wires=0)]
    tape = qml.tape.QuantumScript(ops, [qml.state()])
    state, batched = get_final_state(tape)
    assert batched is False
    U = qml.matrix(qml.RZ(0.37, wires=0), wire_order=[0])
    ref = U @ psi
    np.testing.assert_allclose(state, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.outer(state, np.conj(state)), np.outer(ref, np.conj(ref)), rtol=1e-06, atol=1e-07)

def test_fceg_r1_generic_complex_unitary_action_s4_2():
    rng = np.random.default_rng(7)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    assert np.max(np.abs(U.imag)) > 0.001
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ops = [qml.StatePrep(psi, wires=0), qml.QubitUnitary(U, wires=0)]
    tape = qml.tape.QuantumScript(ops, [qml.state()])
    state, _ = get_final_state(tape)
    ref = U @ psi
    np.testing.assert_allclose(state, ref, rtol=1e-06, atol=1e-07)

def test_fceg_r1_adjoint_roundtrip_noncommuting_s4_3():
    rng = np.random.default_rng(11)
    d = 2
    Z1 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q1, R1 = np.linalg.qr(Z1)
    U1 = Q1 * (np.diag(R1) / np.abs(np.diag(R1)))
    Z2 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q2, R2 = np.linalg.qr(Z2)
    U2 = Q2 * (np.diag(R2) / np.abs(np.diag(R2)))
    assert np.linalg.norm(U1 @ U2 - U2 @ U1) > 0.001
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ops = [qml.StatePrep(psi, wires=0), qml.QubitUnitary(U1, wires=0), qml.QubitUnitary(U2, wires=0), qml.QubitUnitary(U2.conj().T, wires=0), qml.QubitUnitary(U1.conj().T, wires=0)]
    tape = qml.tape.QuantumScript(ops, [qml.state()])
    state, _ = get_final_state(tape)
    np.testing.assert_allclose(state, psi, rtol=1e-06, atol=1e-07)

def test_fceg_r1_phase_rich_odd_y_pauli_s4_4():
    ops = [qml.Hadamard(wires=0), qml.RZ(0.37, wires=0), qml.RY(0.73, wires=0), qml.CNOT(wires=[0, 1]), qml.RX(0.41, wires=1)]
    obs = qml.PauliY(0) @ qml.PauliX(1)
    tape = qml.tape.QuantumScript(ops, [qml.expval(obs)])
    res = simulate(tape)
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0
    for op in ops:
        psi = qml.matrix(op, wire_order=[0, 1]) @ psi
    M = qml.matrix(obs, wire_order=[0, 1])
    ref = np.real(psi.conj() @ (M @ psi))
    np.testing.assert_allclose(res, ref, rtol=1e-06, atol=1e-07)

def test_fceg_r1_local_unitary_invariance_entropy_s4_5():
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    rng = np.random.default_rng(3)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    V = Q * (np.diag(R) / np.abs(np.diag(R)))
    V_full = np.kron(V, np.eye(2))
    psi2 = V_full @ psi

    def entropy(sv):
        M = sv.reshape(2, 2)
        s = np.linalg.svd(M, compute_uv=False)
        p = s ** 2
        p = p[p > 1e-12]
        return -np.sum(p * np.log(p))
    np.testing.assert_allclose(entropy(psi), entropy(psi2), rtol=1e-06, atol=1e-07)

def test_fceg_r1_variance_transform_complex_phase_s4_6():
    ops = [qml.Hadamard(wires=0), qml.RZ(0.37, wires=0), qml.RY(0.73, wires=0)]
    obs = qml.PauliY(0)
    tape = qml.tape.QuantumScript(ops, [qml.var(obs)])
    (new_tape,), post = variance_transform(tape)
    assert len(new_tape.measurements) == 2
    assert isinstance(new_tape.measurements[0], qml.measurements.ExpectationMP)
    assert isinstance(new_tape.measurements[1], qml.measurements.ExpectationMP)
    psi = np.zeros(2, dtype=complex)
    psi[0] = 1.0
    for op in ops:
        psi = qml.matrix(op, wire_order=[0]) @ psi
    M = qml.matrix(obs, wire_order=[0])
    exp = np.real(psi.conj() @ (M @ psi))
    exp2 = np.real(psi.conj() @ (M @ M @ psi))
    ref_var = exp2 - exp ** 2
    res = simulate(tape)
    np.testing.assert_allclose(res, ref_var, rtol=1e-06, atol=1e-07)

def test_fceg_r1_postselection_postprocess_complex_state_s4_7():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    scaled = psi * 0.5
    out, shots = _postselection_postprocess(scaled, False, None)
    np.testing.assert_allclose(out, psi, rtol=1e-06, atol=1e-07)
    assert shots is None
    np.testing.assert_allclose(np.linalg.norm(out), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.simulate import TreeTraversalStack, _FlexShots, _postselection_postprocess, get_final_state, measure_final_state, simulate, split_circuit_at_mcms, prepend_state_prep, insert_mcms, get_measurement_dicts, branch_state, samples_to_counts, counts_to_probs, prune_mcm_samples, update_mcm_samples, variance_transform, measurement_with_no_shots, combine_measurements, combine_measurements_core

def test_fceg_r2_simulate_phase_rich_odd_y_pauli_s5_1():
    """[I1][I6] Complex-phase circuit with odd-Y Pauli observable."""
    ops = [qml.Hadamard(0), qml.RZ(0.37, 0), qml.RY(0.73, 0)]
    tape = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliY(0))])
    res = simulate(tape)
    psi = np.array([1.0, 0.0], dtype=complex)
    psi = qml.matrix(qml.Hadamard(0)) @ psi
    psi = qml.matrix(qml.RZ(0.37, 0)) @ psi
    psi = qml.matrix(qml.RY(0.73, 0)) @ psi
    Y = np.array([[0, -1j], [1j, 0]])
    ref = float(np.real(psi.conj() @ Y @ psi))
    np.testing.assert_allclose(res, ref, rtol=1e-07, atol=1e-08)

def test_fceg_r2_get_final_state_stateprep_roundtrip_s5_2():
    """[O3] StatePrep round-trip: prepend_state_prep then get_final_state recovers state."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    tape = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    new_tape = prepend_state_prep(tape, psi, None, [0])
    assert isinstance(new_tape[0], qml.StatePrep)
    state, batched = get_final_state(new_tape)
    assert not batched
    expected = np.array([psi[1], psi[0]])
    np.testing.assert_allclose(state, expected, rtol=1e-07, atol=1e-08)

def test_fceg_r2_samples_counts_probs_roundtrip_s5_3():
    """[O4] samples_to_counts and counts_to_probs consistency."""
    samples = np.array([0, 1, 1, 0, 1, 1, 0, 0, 1, 0])
    counts = samples_to_counts(samples)
    assert counts == {0: 5, 1: 5}
    probs = counts_to_probs(counts)
    np.testing.assert_allclose(probs[0], 0.5, rtol=1e-09)
    np.testing.assert_allclose(probs[1], 0.5, rtol=1e-09)
    samples2 = np.array([1, 1, 1, 0])
    counts2 = samples_to_counts(samples2)
    assert counts2 == {0: 1, 1: 3}
    probs2 = counts_to_probs(counts2)
    np.testing.assert_allclose(probs2[0], 0.25, rtol=1e-09)
    np.testing.assert_allclose(probs2[1], 0.75, rtol=1e-09)

def test_fceg_r2_postselection_postprocess_norm_and_shots_s5_4():
    """[O1] _postselection_postprocess normalizes state and adjusts shots."""
    state = np.array([0.6, 0.8], dtype=complex)
    new_state, new_shots = _postselection_postprocess(state, False, None)
    np.testing.assert_allclose(new_state, np.array([0.6, 0.8]), rtol=1e-09)
    assert new_shots is None
    shots = qml.measurements.Shots(100)
    new_state2, new_shots2 = _postselection_postprocess(state, False, shots, postselect_mode='fill-shots')
    np.testing.assert_allclose(new_state2, np.array([0.6, 0.8]), rtol=1e-09)
    assert new_shots2.total_shots == 100

def test_fceg_r2_postselection_postprocess_broadcast_raises_s5_5():
    """[O4] Documented exception: broadcasting with postselection raises ValueError."""
    state = np.zeros((2, 4), dtype=complex)
    with pytest.raises(ValueError, match='Cannot postselect on circuits with broadcasting'):
        _postselection_postprocess(state, True, None)

def test_fceg_r2_measure_final_state_mid_measurements_raises_s5_6():
    """[O4] Documented exception: mid_measurements with analytic mode raises TypeError."""
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])
    state = np.array([1.0, 0.0], dtype=complex)
    with pytest.raises(TypeError, match='Native mid-circuit measurements are only supported'):
        measure_final_state(tape, state, False, mid_measurements={})

def test_fceg_r2_combine_measurements_core_expectation_weighted_s5_7():
    """[O1] combine_measurements_core for ExpectationMP is weighted sum."""
    m = qml.expval(qml.PauliZ(0))
    measures = {0: (0.3, 1.0), 1: (0.7, -1.0)}
    res = combine_measurements_core(m, measures)
    np.testing.assert_allclose(res, 0.3 * 1.0 + 0.7 * -1.0, rtol=1e-09)

def test_fceg_r2_combine_measurements_core_probability_weighted_s5_8():
    """[O1] combine_measurements_core for ProbabilityMP is weighted sum."""
    m = qml.probs(wires=0)
    measures = {0: (0.4, np.array([1.0, 0.0])), 1: (0.6, np.array([0.0, 1.0]))}
    res = combine_measurements_core(m, measures)
    np.testing.assert_allclose(res, np.array([0.4, 0.6]), rtol=1e-09)

def test_fceg_r2_combine_measurements_core_sample_concatenate_s5_9():
    """[O1] combine_measurements_core for SampleMP concatenates samples."""
    m = qml.sample(wires=0)
    measures = {0: (0.5, np.array([0, 0])), 1: (0.5, np.array([1, 1, 1]))}
    res = combine_measurements_core(m, measures)
    np.testing.assert_array_equal(res, np.array([0, 0, 1, 1, 1]))

def test_fceg_r2_combine_measurements_core_unsupported_raises_s5_10():
    """[O4] Documented exception: unsupported measurement type raises TypeError."""
    m = qml.var(qml.PauliZ(0))
    with pytest.raises(TypeError, match='Native mid-circuit measurement mode does not support'):
        combine_measurements_core(m, {0: (0.5, 1.0)})

def test_fceg_r2_measurement_with_no_shots_nan_s5_11():
    """[O1] measurement_with_no_shots returns NaN of correct shape."""
    m_prob = qml.probs(wires=[0, 1])
    res = measurement_with_no_shots(m_prob)
    assert res.shape == (4,)
    assert np.all(np.isnan(res))
    m_exp = qml.expval(qml.PauliZ(0))
    res2 = measurement_with_no_shots(m_exp)
    assert np.isnan(res2)

def test_fceg_r2_variance_transform_skip_when_no_variance_s5_12():
    """[O4] variance_transform is identity when no VarianceMP present."""
    tape = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])
    (new_tape,), post = variance_transform(tape)
    assert new_tape is tape
    out = post((np.array([0.5]),))
    np.testing.assert_allclose(out, 0.5, rtol=1e-09)

def test_fceg_r2_tree_traversal_stack_operations_s5_13():
    """[O4] TreeTraversalStack any_is_empty/is_full/prune consistency."""
    stack = TreeTraversalStack(3)
    assert stack.any_is_empty(0)
    assert not stack.is_full(0)
    stack.results_0[0] = 1.0
    assert stack.any_is_empty(0)
    assert not stack.is_full(0)
    stack.results_1[0] = 2.0
    assert not stack.any_is_empty(0)
    assert stack.is_full(0)
    stack.counts[0] = {0: 1, 1: 1}
    stack.probs[0] = {0: 0.5, 1: 0.5}
    stack.states[0] = np.array([1.0, 0.0])
    stack.prune(0)
    assert stack.any_is_empty(0)
    assert stack.counts[0] is None
    assert stack.probs[0] is None
    assert stack.states[0] is None

def test_fceg_r2_update_mcm_samples_ordering_s5_14():
    """[O1] update_mcm_samples writes 0s then 1s at correct offsets."""
    mcm_samples = {1: np.zeros(5, dtype=int)}
    cumcounts = [0, 0]
    samples = np.array([1, 0, 1, 0, 1])
    mcm_samples, cumcounts = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    np.testing.assert_array_equal(mcm_samples[1], np.array([0, 0, 1, 1, 1]))
    assert cumcounts[1] == 5

def test_fceg_r2_get_measurement_dicts_single_measurement_s5_15():
    """[O1] get_measurement_dicts builds branch->(prob, result) mapping."""
    stack = TreeTraversalStack(2)
    stack.probs[0] = {0: 0.3, 1: 0.7}
    stack.results_0[0] = 1.0
    stack.results_1[0] = -1.0
    measurements = [qml.expval(qml.PauliZ(0))]
    dicts = get_measurement_dicts(measurements, stack, 0)
    assert len(dicts) == 1
    assert dicts[0][0] == (0.3, 1.0)
    assert dicts[0][1] == (0.7, -1.0)

def test_fceg_r2_flex_shots_zero_and_int_s5_16():
    """[O4] _FlexShots accepts zero and integer shots."""
    s0 = _FlexShots(0)
    assert s0.total_shots == 0
    s1 = _FlexShots(100)
    assert s1.total_shots == 100
    s2 = _FlexShots([(10, 2), (20, 1)])
    assert s2.total_shots == 40
