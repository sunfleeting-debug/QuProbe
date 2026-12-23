# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.simulate import TreeTraversalStack, _FlexShots, _postselection_postprocess, branch_state, combine_measurements, combine_measurements_core, counts_to_probs, get_final_state, get_measurement_dicts, insert_mcms, measure_final_state, measurement_with_no_shots, prepend_state_prep, prune_mcm_samples, samples_to_counts, simulate, simulate_one_shot_native_mcm, split_circuit_at_mcms, update_mcm_samples, variance_transform

def test_tree_traversal_stack_initialization_s0_1_s0_1_s0_1():
    stack = TreeTraversalStack(3)
    assert stack.counts == [None, None, None]
    assert stack.probs == [None, None, None]
    assert stack.results_0 == [None, None, None]
    assert stack.results_1 == [None, None, None]
    assert stack.states == [None, None, None]

def test_tree_traversal_stack_any_is_empty_and_is_full_s0_2_s0_2_s0_2():
    stack = TreeTraversalStack(2)
    assert stack.any_is_empty(0)
    assert not stack.is_full(0)
    stack.results_0[0] = 1
    assert stack.any_is_empty(0)
    assert not stack.is_full(0)
    stack.results_1[0] = 2
    assert not stack.any_is_empty(0)
    assert stack.is_full(0)

def test_tree_traversal_stack_prune_s0_3_s0_3_s0_3():
    stack = TreeTraversalStack(2)
    stack.counts[1] = {0: 1}
    stack.probs[1] = {0: 0.5}
    stack.results_0[1] = 1
    stack.results_1[1] = 2
    stack.states[1] = np.array([1.0, 0.0])
    stack.prune(1)
    assert stack.counts[1] is None
    assert stack.probs[1] is None
    assert stack.results_0[1] is None
    assert stack.results_1[1] is None
    assert stack.states[1] is None

def test_flex_shots_with_int_s0_4_s0_4_s0_4():
    shots = _FlexShots(10)
    assert shots.total_shots == 10
    assert shots.shot_vector == (qml.measurements.ShotCopies(10, 1),)

def test_flex_shots_with_zero_s0_5_s0_5_s0_5():
    shots = _FlexShots(0)
    assert shots.total_shots == 0

def test_flex_shots_with_list_s0_6_s0_6_s0_6():
    shots = _FlexShots([5, 5])
    assert shots.total_shots == 10

def test_flex_shots_from_existing_s0_7_s0_7_s0_7():
    original = _FlexShots(5)
    copy = _FlexShots(original)
    assert copy.total_shots == 5

def test_postselection_postprocess_batched_raises_s0_8_s0_8_s0_8():
    state = np.zeros((2, 2))
    with pytest.raises(ValueError, match='Cannot postselect on circuits with broadcasting'):
        _postselection_postprocess(state, True, None)

def test_postselection_postprocess_normalizes_state_s0_9_s0_9_s0_9():
    state = np.array([1.0, 1.0])
    new_state, shots = _postselection_postprocess(state, False, None)
    assert np.allclose(new_state, np.array([1.0, 1.0]) / np.sqrt(2))
    assert shots is None

def test_postselection_postprocess_with_shots_s0_10_s0_10_s0_10():
    state = np.array([1.0, 0.0])
    new_state, shots = _postselection_postprocess(state, False, qml.measurements.Shots(10))
    assert np.allclose(new_state, np.array([1.0, 0.0]))
    assert shots.total_shots == 10

def test_get_final_state_empty_circuit_s0_11_s0_11_s0_11():
    circuit = qml.tape.QuantumScript([], [qml.state()])
    state, is_batched = get_final_state(circuit)
    assert np.allclose(state, np.array([1.0]))
    assert not is_batched

def test_get_final_state_single_gate_s0_12_s0_12_s0_12():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.state()])
    state, is_batched = get_final_state(circuit)
    assert np.allclose(state, np.array([0.0, 1.0]))
    assert not is_batched

def test_get_final_state_with_state_prep_s0_13_s0_13_s0_13():
    state_prep = qml.StatePrep(np.array([0.0, 1.0]), wires=[0])
    circuit = qml.tape.QuantumScript([state_prep], [qml.state()])
    state, is_batched = get_final_state(circuit)
    assert np.allclose(state, np.array([0.0, 1.0]))
    assert not is_batched

def test_get_final_state_batched_state_prep_s0_14_s0_14_s0_14():
    state_prep = qml.StatePrep(np.array([[1.0, 0.0], [0.0, 1.0]]), wires=[0])
    circuit = qml.tape.QuantumScript([state_prep], [qml.state()])
    state, is_batched = get_final_state(circuit)
    assert is_batched
    assert state.shape == (2, 2)

def test_get_final_state_bell_state_s0_15_s0_15_s0_15():
    circuit = qml.tape.QuantumScript([qml.Hadamard(0), qml.CNOT([0, 1])], [qml.state()])
    state, is_batched = get_final_state(circuit)
    expected = np.array([1, 0, 0, 1]) / np.sqrt(2)
    assert np.allclose(np.asarray(state).ravel(), expected)
    assert not is_batched

def test_measure_final_state_analytic_single_measurement_s0_16_s0_16_s0_16():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    state = np.array([0.0, 1.0])
    result = measure_final_state(circuit, state, False)
    assert np.isclose(result, -1.0)

def test_measure_final_state_analytic_multiple_measurements_s0_17_s0_17_s0_17():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0)), qml.probs(wires=[0])])
    state = np.array([0.0, 1.0])
    result = measure_final_state(circuit, state, False)
    assert isinstance(result, tuple)
    assert np.isclose(result[0], -1.0)
    assert np.allclose(result[1], np.array([0.0, 1.0]))

def test_measure_final_state_analytic_with_mid_measurements_raises_s0_18_s0_18_s0_18():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    state = np.array([0.0, 1.0])
    with pytest.raises(TypeError, match='Native mid-circuit measurements are only supported'):
        measure_final_state(circuit, state, False, mid_measurements={})

def test_measure_final_state_finite_shots_s0_19_s0_19_s0_19():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))], shots=100)
    state = np.array([0.0, 1.0])
    result = measure_final_state(circuit, state, False, rng=42)
    assert np.isclose(result, -1.0)

def test_measure_final_state_finite_shots_multiple_measurements_s0_20_s0_20_s0_20():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0)), qml.probs(wires=[0])], shots=100)
    state = np.array([0.0, 1.0])
    result = measure_final_state(circuit, state, False, rng=42)
    assert isinstance(result, tuple)
    assert len(result) == 2

def test_simulate_simple_circuit_s0_21_s0_21_s0_21():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    result = simulate(circuit)
    assert np.isclose(result, -1.0)

def test_simulate_bell_state_s0_22_s0_22_s0_22():
    circuit = qml.tape.QuantumScript([qml.Hadamard(0), qml.CNOT([0, 1])], [qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))])
    result = simulate(circuit)
    assert np.isclose(result, 1.0)

def test_simulate_with_state_cache_s0_23_s0_23_s0_23():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    cache = {}
    result = simulate(circuit, state_cache=cache)
    assert np.isclose(result, -1.0)
    assert circuit.hash in cache
    assert np.allclose(cache[circuit.hash], np.array([0.0, 1.0]))

def test_simulate_finite_shots_s0_24_s0_24_s0_24():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))], shots=100)
    result = simulate(circuit, rng=42)
    assert np.isclose(result, -1.0)

def test_simulate_does_not_mutate_original_circuit_s0_25_s0_25_s0_25():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    original_ops = list(circuit.operations)
    simulate(circuit)
    assert circuit.operations == original_ops

def test_split_circuit_at_mcms_no_mcms_s0_26_s0_26_s0_26():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    circuits = split_circuit_at_mcms(circuit)
    assert len(circuits) == 1
    assert circuits[0].operations == circuit.operations

def test_prepend_state_prep_adds_state_prep_s0_27_s0_27_s0_27():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    new_circuit = prepend_state_prep(circuit, None, None, [0])
    assert isinstance(new_circuit.operations[0], qml.operation.StatePrepBase)
    assert len(new_circuit.operations) == 2

def test_prepend_state_prep_skips_if_already_present_s0_28_s0_28_s0_28():
    state_prep = qml.StatePrep(np.array([1.0, 0.0]), wires=[0])
    circuit = qml.tape.QuantumScript([state_prep, qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    new_circuit = prepend_state_prep(circuit, None, None, [0])
    assert new_circuit is circuit

def test_prepend_state_prep_with_given_state_s0_29_s0_29_s0_29():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    state = np.array([0.0, 1.0])
    new_circuit = prepend_state_prep(circuit, state, None, [0])
    assert isinstance(new_circuit.operations[0], qml.operation.StatePrepBase)
    assert np.allclose(new_circuit.operations[0].data[0], state)

def test_insert_mcms_with_shots_returns_unchanged_s0_30_s0_30_s0_30():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))], shots=10)
    results = (1.0,)
    new_results = insert_mcms(circuit, results, {})
    assert new_results == results

def test_insert_mcms_no_mv_returns_unchanged_s0_31_s0_31_s0_31():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    results = (1.0,)
    new_results = insert_mcms(circuit, results, {})
    assert new_results == results

def test_get_measurement_dicts_single_measurement_s0_32_s0_32_s0_32():
    stack = TreeTraversalStack(2)
    stack.probs[0] = {0: 0.5, 1: 0.5}
    stack.results_0[0] = 1.0
    stack.results_1[0] = 2.0
    measurements = [qml.expval(qml.PauliZ(0))]
    dicts = get_measurement_dicts(measurements, stack, 0)
    assert len(dicts) == 1
    assert dicts[0][0] == (0.5, 1.0)
    assert dicts[0][1] == (0.5, 2.0)

def test_get_measurement_dicts_multiple_measurements_s0_33_s0_33_s0_33():
    stack = TreeTraversalStack(2)
    stack.probs[0] = {0: 0.5, 1: 0.5}
    stack.results_0[0] = (1.0, 2.0)
    stack.results_1[0] = (3.0, 4.0)
    measurements = [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(1))]
    dicts = get_measurement_dicts(measurements, stack, 0)
    assert len(dicts) == 2
    assert dicts[0][0] == (0.5, 1.0)
    assert dicts[1][0] == (0.5, 2.0)

def test_branch_state_numpy_branch_0_s0_34_s0_34_s0_34():
    state = np.array([1.0, 1.0]) / np.sqrt(2)
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires([0]))
    new_state = branch_state(state, 0, mcm)
    assert np.allclose(new_state, np.array([1.0, 0.0]))

def test_branch_state_numpy_branch_1_s0_35_s0_35_s0_35():
    state = np.array([1.0, 1.0]) / np.sqrt(2)
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires([0]))
    new_state = branch_state(state, 1, mcm)
    assert np.allclose(new_state, np.array([0.0, 1.0]))

def test_branch_state_with_reset_s0_36_s0_36_s0_36():
    state = np.array([1.0, 1.0]) / np.sqrt(2)
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires([0]), reset=True)
    new_state = branch_state(state, 1, mcm)
    assert np.allclose(new_state, np.array([1.0, 0.0]))

def test_samples_to_counts_s0_37_s0_37_s0_37():
    samples = np.array([0, 1, 1, 0, 1])
    counts = samples_to_counts(samples)
    assert counts == {0: 2, 1: 3}

def test_samples_to_counts_all_zeros_s0_38_s0_38_s0_38():
    samples = np.array([0, 0, 0])
    counts = samples_to_counts(samples)
    assert counts == {0: 3, 1: 0}

def test_counts_to_probs_s0_39_s0_39_s0_39():
    counts = {0: 2, 1: 3}
    probs = counts_to_probs(counts)
    assert np.isclose(probs[0], 0.4)
    assert np.isclose(probs[1], 0.6)

def test_prune_mcm_samples_empty_s0_40_s0_40_s0_40():
    assert prune_mcm_samples({}) == {}

def test_prune_mcm_samples_all_none_s0_41_s0_41_s0_41():
    samples = {'a': None, 'b': None}
    assert prune_mcm_samples(samples) == samples

def test_prune_mcm_samples_no_postselect_s0_42_s0_42_s0_42():
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires([0]))
    samples = {mcm: np.array([0, 1, 0, 1])}
    pruned = prune_mcm_samples(samples)
    assert np.array_equal(pruned[mcm], np.array([0, 1, 0, 1]))

def test_prune_mcm_samples_with_postselect_s0_43_s0_43_s0_43():
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires([0]), postselect=1)
    samples = {mcm: np.array([0, 1, 0, 1])}
    pruned = prune_mcm_samples(samples)
    assert np.array_equal(pruned[mcm], np.array([1, 1]))

def test_update_mcm_samples_no_entry_s0_44_s0_44_s0_44():
    mcm_samples = {}
    cumcounts = [0, 0]
    samples = np.array([0, 1, 1])
    new_samples, new_cumcounts = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    assert new_samples == {}
    assert new_cumcounts == [0, 0]

def test_update_mcm_samples_updates_s0_45_s0_45_s0_45():
    mcm_samples = {1: np.zeros(5, dtype=int)}
    cumcounts = [0, 0]
    samples = np.array([0, 1, 1])
    new_samples, new_cumcounts = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    assert np.array_equal(new_samples[1][:3], np.array([0, 1, 1]))
    assert new_cumcounts[1] == 3

def test_variance_transform_no_variance_s0_46_s0_46_s0_46():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    (new_circuit,), post_processing = variance_transform(circuit)
    assert new_circuit is circuit
    assert post_processing((1.0,)) == 1.0

def test_variance_transform_with_variance_s0_47_s0_47_s0_47():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.var(qml.PauliZ(0))])
    (new_circuit,), post_processing = variance_transform(circuit)
    assert len(new_circuit.measurements) == 2
    assert all((isinstance(m, qml.measurements.ExpectationMP) for m in new_circuit.measurements))
    result = post_processing(((1.0, 1.0),))
    assert np.isclose(result, 0.0)

def test_measurement_with_no_shots_probs_s0_48_s0_48_s0_48():
    mp = qml.probs(wires=[0, 1])
    result = measurement_with_no_shots(mp)
    assert result.shape == (4,)
    assert np.all(np.isnan(result))

def test_measurement_with_no_shots_expval_s0_49_s0_49_s0_49():
    mp = qml.expval(qml.PauliZ(0))
    result = measurement_with_no_shots(mp)
    assert np.isnan(result)

def test_combine_measurements_empty_results_s0_50_s0_50_s0_50():
    measurements = [qml.expval(qml.PauliZ(0))]
    results = []
    mcm_samples = {}
    combined = combine_measurements(measurements, results, mcm_samples)
    assert np.isnan(combined)

def test_combine_measurements_core_counts_s0_51_s0_51_s0_51():
    mp = qml.counts(wires=[0])
    measures = {0: (0.5, {0: 2, 1: 3}), 1: (0.5, {0: 1, 1: 4})}
    result = combine_measurements_core(mp, measures)
    assert result == {0: 3, 1: 7}

def test_combine_measurements_core_expval_s0_52_s0_52_s0_52():
    mp = qml.expval(qml.PauliZ(0))
    measures = {0: (0.5, 1.0), 1: (0.5, -1.0)}
    result = combine_measurements_core(mp, measures)
    assert np.isclose(result, 0.0)

def test_combine_measurements_core_probs_s0_53_s0_53_s0_53():
    mp = qml.probs(wires=[0])
    measures = {0: (0.5, np.array([1.0, 0.0])), 1: (0.5, np.array([0.0, 1.0]))}
    result = combine_measurements_core(mp, measures)
    assert np.allclose(result, np.array([0.5, 0.5]))

def test_combine_measurements_core_samples_s0_54_s0_54_s0_54():
    mp = qml.sample(wires=[0])
    measures = {0: (0.5, np.array([0, 0])), 1: (0.5, np.array([1, 1]))}
    result = combine_measurements_core(mp, measures)
    assert np.array_equal(result, np.array([0, 0, 1, 1]))

def test_simulate_one_shot_native_mcm_simple_s0_55_s0_55_s0_55():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))], shots=1)
    result = simulate_one_shot_native_mcm(circuit, rng=42)
    assert np.isclose(result, -1.0)
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit import simulate as sim_mod
from pennylane.devices.qubit.simulate import TreeTraversalStack, _FlexShots, _postselection_postprocess, branch_state, combine_measurements, combine_measurements_core, counts_to_probs, get_measurement_dicts, insert_mcms, measurement_with_no_shots, prepend_state_prep, prune_mcm_samples, samples_to_counts, split_circuit_at_mcms, update_mcm_samples, variance_transform

def test_tree_traversal_stack_initial_state_s1_1_s0_56_s0_56():
    stack = TreeTraversalStack(3)
    assert stack.counts == [None, None, None]
    assert stack.probs == [None, None, None]
    assert stack.results_0 == [None, None, None]
    assert stack.results_1 == [None, None, None]
    assert stack.states == [None, None, None]

def test_tree_traversal_stack_any_is_empty_and_is_full_s1_2_s0_57_s0_57():
    stack = TreeTraversalStack(2)
    assert stack.any_is_empty(0)
    assert not stack.is_full(0)
    stack.results_0[0] = 1
    assert stack.any_is_empty(0)
    assert not stack.is_full(0)
    stack.results_1[0] = 2
    assert not stack.any_is_empty(0)
    assert stack.is_full(0)

def test_tree_traversal_stack_prune_resets_all_fields_s1_3_s0_58_s0_58():
    stack = TreeTraversalStack(2)
    stack.counts[1] = {0: 1}
    stack.probs[1] = {0: 0.5}
    stack.results_0[1] = 'a'
    stack.results_1[1] = 'b'
    stack.states[1] = np.array([1.0])
    stack.prune(1)
    assert stack.counts[1] is None
    assert stack.probs[1] is None
    assert stack.results_0[1] is None
    assert stack.results_1[1] is None
    assert stack.states[1] is None

def test_flex_shots_zero_int_s1_4_s0_59_s0_59():
    shots = _FlexShots(0)
    assert shots.total_shots == 0
    assert shots.shot_vector == (qml.measurements.ShotCopies(0, 1),)

def test_flex_shots_from_other_flex_shots_s1_5_s0_60_s0_60():
    original = _FlexShots(5)
    copy = _FlexShots(original)
    assert copy.total_shots == 5

def test_flex_shots_from_list_of_ints_s1_6_s0_61_s0_61():
    shots = _FlexShots([2, 3])
    assert shots.total_shots == 5
    assert len(shots.shot_vector) == 2

def test_flex_shots_from_list_of_tuples_s1_7_s0_62_s0_62():
    shots = _FlexShots([(2, 1), (3, 2)])
    assert shots.total_shots == 8

def test_postselection_postprocess_batched_raises_s1_8_s0_63_s0_63():
    state = np.zeros((2, 2))
    with pytest.raises(ValueError, match='Cannot postselect on circuits with broadcasting'):
        _postselection_postprocess(state, True, None)

def test_postselection_postprocess_normalizes_state_s1_9_s0_64_s0_64():
    state = np.array([1.0, 1.0])
    new_state, new_shots = _postselection_postprocess(state, False, None)
    assert np.allclose(new_state, np.array([1.0, 1.0]) / np.sqrt(2))
    assert new_shots is None

def test_postselection_postprocess_zero_norm_state_s1_10_s0_65_s0_65():
    state = np.array([0.0, 0.0])
    new_state, _ = _postselection_postprocess(state, False, None)
    assert new_state.shape == (2,)

def test_postselection_postprocess_fill_shots_mode_s1_11_s0_66_s0_66():
    state = np.array([1.0, 0.0])
    shots = qml.measurements.Shots(10)
    new_state, new_shots = _postselection_postprocess(state, False, shots, postselect_mode='fill-shots')
    assert new_shots.total_shots == 10
    assert np.allclose(new_state, np.array([1.0, 0.0]))

def test_postselection_postprocess_binomial_reduces_shots_s1_12_s0_67_s0_67():
    state = np.array([1.0, 0.0])
    shots = qml.measurements.Shots(10)
    rng = np.random.default_rng(42)
    _, new_shots = _postselection_postprocess(state, False, shots, rng=rng)
    assert new_shots.total_shots <= 10

def test_split_circuit_at_mcms_no_mcms_s1_13_s0_68_s0_68():
    ops = [qml.PauliX(0)]
    measurements = [qml.expval(qml.PauliZ(0))]
    circuit = qml.tape.QuantumScript(ops, measurements, shots=10)
    circuits = split_circuit_at_mcms(circuit)
    assert len(circuits) == 1
    assert circuits[0].operations == ops

def test_split_circuit_at_mcms_filters_mv_measurements_s1_14_s0_69_s0_69():
    m = qml.measure(0)
    ops = [qml.Hadamard(0), m]
    measurements = [qml.expval(m), qml.expval(qml.PauliZ(0))]
    circuit = qml.tape.QuantumScript(ops, measurements, shots=10)
    circuits = split_circuit_at_mcms(circuit)
    assert all((meas.mv is None for meas in circuits[-1].measurements))

def test_prepend_state_prep_returns_same_if_already_prep_s1_15_s0_70_s0_70():
    circuit = qml.tape.QuantumScript([qml.StatePrep(np.array([1.0, 0.0]), wires=[0])], [])
    result = prepend_state_prep(circuit, None, None, [0])
    assert result is circuit

def test_prepend_state_prep_adds_state_prep_s1_16_s0_71_s0_71():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [])
    result = prepend_state_prep(circuit, None, None, [0])
    assert isinstance(result.operations[0], qml.StatePrep)
    assert len(result.operations) == 2

def test_prepend_state_prep_uses_provided_state_s1_17_s0_72_s0_72():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [])
    state = np.array([0.0, 1.0])
    result = prepend_state_prep(circuit, state, None, [0])
    assert np.allclose(result.operations[0].data[0], state)

def test_insert_mcms_returns_unchanged_with_shots_s1_18_s0_73_s0_73():
    circuit = qml.tape.QuantumScript([], [qml.expval(qml.PauliZ(0))], shots=10)
    results = [0.5]
    out = insert_mcms(circuit, results, {})
    assert out is results

def test_insert_mcms_returns_unchanged_no_mv_s1_19_s0_74_s0_74():
    circuit = qml.tape.QuantumScript([], [qml.expval(qml.PauliZ(0))], shots=None)
    results = [0.5]
    out = insert_mcms(circuit, results, {})
    assert out is results

def test_get_measurement_dicts_single_measurement_s1_20_s0_75_s0_75():
    stack = TreeTraversalStack(1)
    stack.probs[0] = {0: 0.5, 1: 0.5}
    stack.results_0[0] = 0.1
    stack.results_1[0] = 0.2
    measurements = [qml.expval(qml.PauliZ(0))]
    dicts = get_measurement_dicts(measurements, stack, 0)
    assert len(dicts) == 1
    assert dicts[0][0] == (0.5, 0.1)
    assert dicts[0][1] == (0.5, 0.2)

def test_get_measurement_dicts_multiple_measurements_s1_21_s0_76_s0_76():
    stack = TreeTraversalStack(1)
    stack.probs[0] = {0: 0.5, 1: 0.5}
    stack.results_0[0] = (0.1, 0.2)
    stack.results_1[0] = (0.3, 0.4)
    measurements = [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(1))]
    dicts = get_measurement_dicts(measurements, stack, 0)
    assert len(dicts) == 2
    assert dicts[0][0] == (0.5, 0.1)
    assert dicts[1][1] == (0.5, 0.4)

def test_samples_to_counts_s1_22_s0_77_s0_77():
    samples = np.array([0, 1, 1, 0, 1])
    counts = samples_to_counts(samples)
    assert counts == {0: 2, 1: 3}

def test_samples_to_counts_all_zeros_s1_23_s0_78_s0_78():
    samples = np.array([0, 0, 0])
    counts = samples_to_counts(samples)
    assert counts == {0: 3, 1: 0}

def test_counts_to_probs_s1_24_s0_79_s0_79():
    counts = {0: 2, 1: 3}
    probs = counts_to_probs(counts)
    assert np.allclose(probs[0], 0.4)
    assert np.allclose(probs[1], 0.6)

def test_prune_mcm_samples_empty_s1_25_s0_80_s0_80():
    assert prune_mcm_samples({}) == {}

def test_prune_mcm_samples_all_none_s1_26_s0_81_s0_81():
    result = prune_mcm_samples({1: None, 2: None})
    assert result == {1: None, 2: None}

def test_update_mcm_samples_skips_missing_depth_s1_27_s0_82_s0_82():
    mcm_samples = {1: np.array([0, 0, 0, 0])}
    cumcounts = [0, 0]
    samples = np.array([1, 0, 1])
    new_samples, new_cumcounts = update_mcm_samples(samples, mcm_samples, 2, cumcounts)
    assert new_samples is mcm_samples
    assert new_cumcounts is cumcounts

def test_update_mcm_samples_skips_none_s1_28_s0_83_s0_83():
    mcm_samples = {1: None}
    cumcounts = [0, 0]
    samples = np.array([1, 0, 1])
    new_samples, new_cumcounts = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    assert new_samples is mcm_samples

def test_update_mcm_samples_updates_correctly_s1_29_s0_84_s0_84():
    mcm_samples = {1: np.zeros(5, dtype=int)}
    cumcounts = [0, 0]
    samples = np.array([1, 0, 1, 1, 0])
    new_samples, new_cumcounts = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    assert new_cumcounts[1] == 5
    assert np.array_equal(new_samples[1], np.array([0, 0, 1, 1, 1]))

def test_variance_transform_replaces_variance_s1_30_s0_85_s0_85():
    circuit = qml.tape.QuantumScript([], [qml.var(qml.PauliZ(0))])
    (new_circuit,), post = variance_transform(circuit)
    assert len(new_circuit.measurements) == 2
    assert all((isinstance(m, qml.measurements.ExpectationMP) for m in new_circuit.measurements))

def test_variance_transform_post_processing_s1_31_s0_86_s0_86():
    circuit = qml.tape.QuantumScript([], [qml.var(qml.PauliZ(0))])
    (new_circuit,), post = variance_transform(circuit)
    result = post(([1.0, 0.5],))
    assert np.allclose(result, 0.75)

def test_measurement_with_no_shots_probability_s1_32_s0_87_s0_87():
    m = qml.probs(wires=[0, 1])
    result = measurement_with_no_shots(m)
    assert result.shape == (4,)
    assert np.all(np.isnan(result))

def test_measurement_with_no_shots_other_s1_33_s0_88_s0_88():
    m = qml.expval(qml.PauliZ(0))
    result = measurement_with_no_shots(m)
    assert np.isnan(result)

def test_combine_measurements_core_unsupported_raises_s1_34_s0_89_s0_89():
    m = qml.var(qml.PauliZ(0))
    with pytest.raises(TypeError, match='Native mid-circuit measurement mode does not support'):
        combine_measurements_core(m, {})

def test_combine_measurements_core_counts_s1_35_s0_90_s0_90():
    m = qml.counts(wires=[0])
    measures = {0: (0.5, {0: 3, 1: 2}), 1: (0.5, {0: 1, 1: 4})}
    result = combine_measurements_core(m, measures)
    assert result == {0: 4, 1: 6}

def test_combine_measurements_core_expectation_s1_36_s0_91_s0_91():
    m = qml.expval(qml.PauliZ(0))
    measures = {0: (0.5, 1.0), 1: (0.5, -1.0)}
    result = combine_measurements_core(m, measures)
    assert np.allclose(result, 0.0)

def test_combine_measurements_core_probability_s1_37_s0_92_s0_92():
    m = qml.probs(wires=[0])
    measures = {0: (0.5, np.array([1.0, 0.0])), 1: (0.5, np.array([0.0, 1.0]))}
    result = combine_measurements_core(m, measures)
    assert np.allclose(result, np.array([0.5, 0.5]))

def test_combine_measurements_core_samples_s1_38_s0_93_s0_93():
    m = qml.sample(wires=[0])
    measures = {0: (0.5, np.array([0, 0])), 1: (0.5, np.array([1, 1]))}
    result = combine_measurements_core(m, measures)
    assert np.array_equal(result, np.array([0, 0, 1, 1]))

def test_combine_measurements_single_measurement_s1_39_s0_94_s0_94():
    m = qml.expval(qml.PauliZ(0))
    results = [{0: (0.5, 1.0), 1: (0.5, -1.0)}]
    out = combine_measurements([m], results, {})
    assert np.allclose(out, 0.0)

def test_combine_measurements_multiple_measurements_s1_40_s0_95_s0_95():
    m1 = qml.expval(qml.PauliZ(0))
    m2 = qml.expval(qml.PauliZ(1))
    results = [{0: (0.5, 1.0), 1: (0.5, -1.0)}, {0: (0.5, 0.5), 1: (0.5, 0.5)}]
    out = combine_measurements([m1, m2], results, {})
    assert len(out) == 2
    assert np.allclose(out[0], 0.0)
    assert np.allclose(out[1], 0.5)

def test_combine_measurements_empty_results_returns_nan_s1_41_s0_96_s0_96():
    m = qml.expval(qml.PauliZ(0))
    out = combine_measurements([m], [], {})
    assert np.isnan(out)

def test_combine_measurements_empty_branch_returns_nan_s1_42_s0_97_s0_97():
    m = qml.expval(qml.PauliZ(0))
    results = [{}]
    out = combine_measurements([m], results, {})
    assert np.isnan(out)

def test_simulate_uses_ops_key_for_state_and_meas_key_for_measurement_s1_1_s0_98(monkeypatch):
    import sys
    import pennylane as qml
    from pennylane.devices.qubit import simulate as simulate_func
    simulate_module = sys.modules[simulate_func.__module__]
    calls = {}

    def fake_jax_random_split(prng_key, num=None):
        if num is None:
            return ('ops_key', 'meas_key')
        return [f'key_{i}' for i in range(num)]

    def fake_get_final_state(circuit, debugger=None, prng_key=None, **kwargs):
        calls['get_final_state_prng_key'] = prng_key
        return (qml.math.array([1.0, 0.0]), False)

    def fake_measure_final_state(circuit, state, is_state_batched, debugger=None, prng_key=None, **kwargs):
        calls['measure_final_state_prng_key'] = prng_key
        return (0.0,)
    monkeypatch.setattr(simulate_module, 'jax_random_split', fake_jax_random_split)
    monkeypatch.setattr(simulate_module, 'get_final_state', fake_get_final_state)
    monkeypatch.setattr(simulate_module, 'measure_final_state', fake_measure_final_state)
    circuit = qml.tape.QuantumScript([qml.RX(0.1, wires=0)], [qml.expval(qml.PauliZ(0))])
    simulate_func(circuit, prng_key='root_key')
    assert calls['get_final_state_prng_key'] == 'ops_key'
    assert calls['measure_final_state_prng_key'] == 'meas_key'

# === Segment 1 ===
def test_split_circuit_at_mcms_excludes_mcm_from_next_segment_s1_1():
    import pennylane as qml
    from pennylane.devices.qubit.simulate import split_circuit_at_mcms
    from pennylane.measurements import MidMeasureMP
    ops = [qml.RX(0.1, wires=0), MidMeasureMP(wires=qml.wires.Wires(0)), qml.RY(0.2, wires=0), MidMeasureMP(wires=qml.wires.Wires(0)), qml.RZ(0.3, wires=0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))])
    segments = split_circuit_at_mcms(circuit)
    assert len(segments) == 3
    assert len(segments[0].operations) == 1
    assert isinstance(segments[0].operations[0], qml.RX)
    assert len(segments[1].operations) == 1
    assert isinstance(segments[1].operations[0], qml.RY)
    assert len(segments[2].operations) == 1
    assert isinstance(segments[2].operations[0], qml.RZ)
