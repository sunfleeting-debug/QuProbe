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
from collections import Counter
import pennylane as qml
from pennylane.devices.qubit.simulate import TreeTraversalStack, _FlexShots, _postselection_postprocess, get_final_state, measure_final_state, simulate, simulate_one_shot_native_mcm, split_circuit_at_mcms, prepend_state_prep, insert_mcms, get_measurement_dicts, branch_state, samples_to_counts, counts_to_probs, prune_mcm_samples, update_mcm_samples, variance_transform, measurement_with_no_shots, combine_measurements, combine_measurements_core

def test_qsc_r1_tree_stack_any_is_empty_and_is_full_s4_1():
    stack = TreeTraversalStack(3)
    for d in range(3):
        assert stack.any_is_empty(d) is True
        assert stack.is_full(d) is False
    stack.results_0[1] = 'a'
    assert stack.any_is_empty(1) is True
    assert stack.is_full(1) is False
    stack.results_1[1] = 'b'
    assert stack.any_is_empty(1) is False
    assert stack.is_full(1) is True
    assert stack.any_is_empty(0) is True
    assert stack.is_full(2) is False

def test_qsc_r1_tree_stack_prune_resets_all_fields_s4_2():
    stack = TreeTraversalStack(2)
    stack.counts[0] = {0: 3, 1: 5}
    stack.probs[0] = {0: 0.3, 1: 0.7}
    stack.results_0[0] = (1, 2)
    stack.results_1[0] = (3, 4)
    stack.states[0] = np.array([1.0, 0.0])
    stack.prune(0)
    assert stack.counts[0] is None
    assert stack.probs[0] is None
    assert stack.results_0[0] is None
    assert stack.results_1[0] is None
    assert stack.states[0] is None
    stack.counts[1] = 'keep'
    stack.prune(0)
    assert stack.counts[1] == 'keep'

def test_qsc_r1_flex_shots_int_and_zero_s4_3():
    s = _FlexShots(0)
    assert s.total_shots == 0
    assert s.shot_vector == (qml.measurements.ShotCopies(0, 1),)
    s2 = _FlexShots(7)
    assert s2.total_shots == 7

def test_qsc_r1_flex_shots_tuple_list_s4_4():
    s = _FlexShots([(3, 2), (5, 1)])
    assert s.total_shots == 3 * 2 + 5 * 1
    assert len(s.shot_vector) == 2

def test_qsc_r1_flex_shots_copy_constructor_s4_5():
    s = _FlexShots(4)
    s2 = _FlexShots(s)
    assert s2.total_shots == 4

def test_qsc_r1_flex_shots_tuple_shots_s4_6():
    s = _FlexShots([(10, 3)])
    assert s.total_shots == 30

def test_qsc_r1_postselection_postprocess_normalizes_state_s4_7():
    psi = np.array([1.0 + 1j, 1.0 - 1j], dtype=complex)
    norm = np.linalg.norm(psi)
    state, shots = _postselection_postprocess(psi, False, None)
    np.testing.assert_allclose(state, psi / norm, rtol=1e-10, atol=1e-12)
    assert shots is None

def test_qsc_r1_postselection_postprocess_batched_raises_s4_8():
    psi = np.zeros((2, 4), dtype=complex)
    with pytest.raises(ValueError, match='Cannot postselect on circuits with broadcasting'):
        _postselection_postprocess(psi, True, None)

def test_qsc_r1_postselection_postprocess_zero_norm_s4_9():
    psi = np.zeros(4, dtype=complex)
    state, shots = _postselection_postprocess(psi, False, None)
    assert shots is None

def test_qsc_r1_postselection_postprocess_with_shots_s4_10():
    psi = np.array([1.0, 0.0], dtype=complex)
    shots = qml.measurements.Shots(100)
    state, new_shots = _postselection_postprocess(psi, False, shots, rng=np.random.default_rng(42))
    np.testing.assert_allclose(state, psi, rtol=1e-10, atol=1e-12)
    assert new_shots is not None
    assert new_shots.total_shots <= 100

def test_qsc_r1_postselection_postprocess_fill_shots_mode_s4_11():
    psi = np.array([1.0, 0.0], dtype=complex)
    shots = qml.measurements.Shots(100)
    state, new_shots = _postselection_postprocess(psi, False, shots, postselect_mode='fill-shots', rng=np.random.default_rng(42))
    np.testing.assert_allclose(state, psi, rtol=1e-10, atol=1e-12)
    assert new_shots.total_shots == 100

def test_qsc_r1_get_final_state_complex_phase_rotation_s4_12():
    ops = [qml.Hadamard(0), qml.RZ(np.pi / 3, 0)]
    circuit = qml.tape.QuantumScript(ops, [qml.state()])
    state, _ = get_final_state(circuit)
    expected = np.array([np.exp(-1j * np.pi / 6), np.exp(1j * np.pi / 6)]) / np.sqrt(2)
    np.testing.assert_allclose(state, expected, rtol=1e-08, atol=1e-09)

def test_qsc_r1_get_final_state_with_state_prep_s4_13():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ops = [qml.StatePrep(psi, wires=0), qml.PauliX(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.state()])
    state, _ = get_final_state(circuit)
    expected = np.array([psi[1], psi[0]])
    np.testing.assert_allclose(state, expected, rtol=1e-08, atol=1e-09)

def test_qsc_r1_get_final_state_batched_prep_s4_14():
    psi = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
    ops = [qml.StatePrep(psi, wires=0)]
    circuit = qml.tape.QuantumScript(ops, [qml.state()])
    state, is_batched = get_final_state(circuit)
    assert is_batched is True
    assert state.shape == (2, 2)

def test_qsc_r1_measure_final_state_expval_s4_15():
    psi = np.array([1.0, 0.0], dtype=complex)
    circuit = qml.tape.QuantumScript([], [qml.expval(qml.PauliZ(0))])
    res = measure_final_state(circuit, psi, False)
    np.testing.assert_allclose(res, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_measure_final_state_multiple_measurements_s4_16():
    psi = np.array([1.0, 0.0], dtype=complex)
    circuit = qml.tape.QuantumScript([], [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(0))])
    res = measure_final_state(circuit, psi, False)
    assert isinstance(res, tuple)
    np.testing.assert_allclose(res[0], 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(res[1], 0.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_measure_final_state_mid_measurements_no_shots_raises_s4_17():
    psi = np.array([1.0, 0.0], dtype=complex)
    circuit = qml.tape.QuantumScript([], [qml.expval(qml.PauliZ(0))])
    with pytest.raises(TypeError, match='Native mid-circuit measurements are only supported'):
        measure_final_state(circuit, psi, False, mid_measurements={})

def test_qsc_r1_measure_final_state_with_shots_s4_18():
    psi = np.array([1.0, 0.0], dtype=complex)
    circuit = qml.tape.QuantumScript([], [qml.expval(qml.PauliZ(0))], shots=100)
    res = measure_final_state(circuit, psi, False, rng=42)
    np.testing.assert_allclose(res, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_simulate_bell_expval_s4_19():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 1.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_complex_phase_rotation_s4_20():
    ops = [qml.Hadamard(0), qml.RZ(np.pi / 3, 0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliY(0))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, np.sqrt(3) / 2, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_state_cache_s4_21():
    ops = [qml.Hadamard(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))])
    cache = {}
    res = simulate(circuit, state_cache=cache)
    assert circuit.hash in cache
    np.testing.assert_allclose(cache[circuit.hash], np.array([1, 1]) / np.sqrt(2), rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_zero_shots_analytic_s4_22():
    ops = [qml.Hadamard(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 0.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_complex_phase_observable_s4_23():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ops = [qml.StatePrep(psi, wires=0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliY(0))])
    res = simulate(circuit)
    expected = 2 * np.imag(np.conj(psi[0]) * psi[1])
    np.testing.assert_allclose(res, expected, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_entangled_complex_phase_s4_24():
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    ops = [qml.StatePrep(psi, wires=[0, 1])]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliX(0) @ qml.PauliX(1))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 0.5, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_odd_y_pauli_string_s4_25():
    ops = [qml.Hadamard(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliY(0))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 0.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_xyx_pauli_string_s4_26():
    ops = [qml.Hadamard(0), qml.Hadamard(1), qml.Hadamard(2)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliX(0) @ qml.PauliY(1) @ qml.PauliX(2))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 0.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_noncommuting_observables_s4_27():
    ops = [qml.Hadamard(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliX(0)), qml.expval(qml.PauliY(0))])
    res = simulate(circuit)
    np.testing.assert_allclose(res[0], 1.0, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[1], 0.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_adjoint_roundtrip_s4_28():
    ops = [qml.RZ(0.37, 0), qml.adjoint(qml.RZ(0.37, 0))]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 1.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_adjoint_complex_phase_s4_29():
    ops = [qml.PhaseShift(0.73, 0), qml.adjoint(qml.PhaseShift(0.73, 0))]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 1.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_local_unitary_invariance_s4_30():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.RZ(0.37, 0), qml.RZ(0.73, 1)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 1.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_cross_path_simulate_vs_manual_s4_31():
    ops = [qml.Hadamard(0), qml.RZ(0.37, 0), qml.CNOT([0, 1])]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))])
    res_sim = simulate(circuit)
    state, is_batched = get_final_state(circuit)
    res_manual = measure_final_state(circuit, state, is_batched)
    np.testing.assert_allclose(res_sim, res_manual, rtol=1e-10, atol=1e-12)

def test_qsc_r1_simulate_generic_complex_unitary_s4_32():
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)
    ops = [qml.QubitUnitary(U, wires=0)]
    circuit = qml.tape.QuantumScript(ops, [qml.state()])
    state, _ = get_final_state(circuit)
    np.testing.assert_allclose(state, U[:, 0], rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_asymmetric_2qubit_gate_s4_33():
    ops = [qml.Hadamard(0), qml.CRX(0.37, [0, 1])]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(1))])
    res = simulate(circuit)
    expected = (1 + np.cos(0.37)) / 2
    np.testing.assert_allclose(res, expected, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_incommensurate_angles_s4_34():
    ops = [qml.RX(0.37, 0), qml.RY(0.73, 0), qml.RZ(0.91, 0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))])
    res = simulate(circuit)

    def rx(t):
        c, s = (np.cos(t / 2), np.sin(t / 2))
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

    def ry(t):
        c, s = (np.cos(t / 2), np.sin(t / 2))
        return np.array([[c, -s], [s, c]], dtype=complex)

    def rz(t):
        return np.array([[np.exp(-1j * t / 2), 0], [0, np.exp(1j * t / 2)]], dtype=complex)
    U = rz(0.91) @ ry(0.73) @ rx(0.37)
    psi = U @ np.array([1, 0], dtype=complex)
    expected = np.real(np.conj(psi[0]) * psi[0] - np.conj(psi[1]) * psi[1])
    np.testing.assert_allclose(res, expected, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_shots_multiple_measurements_s4_35():
    ops = [qml.Hadamard(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(0))], shots=1000)
    res = simulate(circuit, rng=42)
    assert isinstance(res, tuple)
    assert len(res) == 2
    assert abs(res[0]) < 0.2
    assert abs(res[1] - 1.0) < 0.2

def test_qsc_r1_simulate_partitioned_shots_s4_36():
    ops = [qml.Hadamard(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))], shots=[(100, 2)])
    res = simulate(circuit, rng=42)
    assert isinstance(res, tuple)
    assert len(res) == 2

def test_qsc_r1_simulate_stateprep_complex_phase_s4_37():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ops = [qml.StatePrep(psi, wires=0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))])
    res = simulate(circuit)
    expected = np.real(np.abs(psi[0]) ** 2 - np.abs(psi[1]) ** 2)
    np.testing.assert_allclose(res, expected, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_odd_y_with_phase_s4_38():
    ops = [qml.Hadamard(0), qml.S(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliY(0))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 1.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_even_y_s4_39():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliY(0) @ qml.PauliY(1))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, -1.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_t_gate_s4_40():
    ops = [qml.Hadamard(0), qml.T(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliY(0))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, np.sqrt(2) / 2, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_s_gate_s4_41():
    ops = [qml.Hadamard(0), qml.S(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliY(0))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 1.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_non_self_inverse_s4_42():
    ops = [qml.Hadamard(0), qml.T(0), qml.T(0), qml.T(0), qml.T(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 0.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_asymmetric_controlled_s4_43():
    ops = [qml.Hadamard(0), qml.CRY(0.73, [0, 1])]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(1))])
    res = simulate(circuit)
    expected = (1 + np.cos(0.73)) / 2
    np.testing.assert_allclose(res, expected, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_3qubit_odd_y_s4_44():
    ops = [qml.Hadamard(0), qml.Hadamard(1), qml.S(1), qml.Hadamard(2)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliX(0) @ qml.PauliY(1) @ qml.PauliX(2))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 1.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_3qubit_even_y_s4_45():
    ops = [qml.Hadamard(0), qml.S(0), qml.Hadamard(1), qml.Hadamard(2), qml.S(2)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliY(0) @ qml.PauliX(1) @ qml.PauliY(2))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 1.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_noncommuting_2qubit_s4_46():
    ops = [qml.Hadamard(0), qml.Hadamard(1)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliX(0) @ qml.PauliX(1)), qml.expval(qml.PauliY(0) @ qml.PauliY(1))])
    res = simulate(circuit)
    np.testing.assert_allclose(res[0], 1.0, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(res[1], 0.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_simulate_adjoint_complex_unitary_s4_47():
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    ops = [qml.QubitUnitary(U, wires=0), qml.adjoint(qml.QubitUnitary(U, wires=0))]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 1.0, rtol=1e-08, atol=1e-09)

def test_qsc_r1_split_circuit_at_mcms_no_mcms_s4_48():
    ops = [qml.Hadamard(0), qml.PauliX(1)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))])
    circuits = split_circuit_at_mcms(circuit)
    assert len(circuits) == 1
    assert len(circuits[0].operations) == 2

def test_qsc_r1_prepend_state_prep_adds_stateprep_s4_49():
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    new_circuit = prepend_state_prep(circuit, None, None, [0])
    assert len(new_circuit.operations) == 2
    assert isinstance(new_circuit.operations[0], qml.StatePrep)
    assert isinstance(new_circuit.operations[1], qml.PauliX)

def test_qsc_r1_prepend_state_prep_existing_stateprep_unchanged_s4_50():
    psi = np.array([1.0, 0.0], dtype=complex)
    circuit = qml.tape.QuantumScript([qml.StatePrep(psi, wires=0), qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    new_circuit = prepend_state_prep(circuit, None, None, [0])
    assert len(new_circuit.operations) == 2
    assert isinstance(new_circuit.operations[0], qml.StatePrep)

def test_qsc_r1_prepend_state_prep_with_explicit_state_s4_51():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    new_circuit = prepend_state_prep(circuit, psi, None, [0])
    assert isinstance(new_circuit.operations[0], qml.StatePrep)
    np.testing.assert_allclose(new_circuit.operations[0].parameters[0], psi, rtol=1e-10, atol=1e-12)

def test_qsc_r1_insert_mcms_with_shots_returns_unchanged_s4_52():
    circuit = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))], shots=10)
    results = (0.5,)
    out = insert_mcms(circuit, results, {})
    assert out == results

def test_qsc_r1_insert_mcms_no_mv_returns_unchanged_s4_53():
    circuit = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])
    results = (0.5,)
    out = insert_mcms(circuit, results, {})
    assert out == results

def test_qsc_r1_get_measurement_dicts_single_measurement_s4_54():
    stack = TreeTraversalStack(2)
    stack.probs[0] = {0: 0.3, 1: 0.7}
    stack.results_0[0] = 0.5
    stack.results_1[0] = -0.5
    measurements = [qml.expval(qml.PauliZ(0))]
    dicts = get_measurement_dicts(measurements, stack, 0)
    assert len(dicts) == 1
    assert dicts[0][0] == (0.3, 0.5)
    assert dicts[0][1] == (0.7, -0.5)

def test_qsc_r1_get_measurement_dicts_multiple_measurements_s4_55():
    stack = TreeTraversalStack(2)
    stack.probs[0] = {0: 0.4, 1: 0.6}
    stack.results_0[0] = (1.0, 2.0)
    stack.results_1[0] = (3.0, 4.0)
    measurements = [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(0))]
    dicts = get_measurement_dicts(measurements, stack, 0)
    assert len(dicts) == 2
    assert dicts[0][0] == (0.4, 1.0)
    assert dicts[0][1] == (0.6, 3.0)
    assert dicts[1][0] == (0.4, 2.0)
    assert dicts[1][1] == (0.6, 4.0)

def test_qsc_r1_samples_to_counts_s4_56():
    samples = np.array([0, 1, 1, 0, 1, 0, 0])
    counts = samples_to_counts(samples)
    assert counts == {0: 4, 1: 3}

def test_qsc_r1_samples_to_counts_all_ones_s4_57():
    samples = np.array([1, 1, 1])
    counts = samples_to_counts(samples)
    assert counts == {0: 0, 1: 3}

def test_qsc_r1_samples_to_counts_zeros_s4_58():
    samples = np.zeros(5, dtype=int)
    counts = samples_to_counts(samples)
    assert counts == {0: 5, 1: 0}

def test_qsc_r1_counts_to_probs_s4_59():
    counts = {0: 3, 1: 7}
    probs = counts_to_probs(counts)
    np.testing.assert_allclose(probs[0], 0.3, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(probs[1], 0.7, rtol=1e-10, atol=1e-12)

def test_qsc_r1_counts_to_probs_roundtrip_s4_60():
    samples = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 1])
    counts = samples_to_counts(samples)
    probs = counts_to_probs(counts)
    total = sum(probs.values())
    np.testing.assert_allclose(total, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_prune_mcm_samples_empty_s4_61():
    assert prune_mcm_samples({}) == {}

def test_qsc_r1_update_mcm_samples_basic_s4_62():
    samples = np.array([0, 1, 1, 0])
    mcm_samples = {1: np.zeros(4, dtype=int)}
    cumcounts = [0, 0]
    mcm_samples, cumcounts = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    np.testing.assert_array_equal(mcm_samples[1], np.array([0, 0, 1, 1]))
    assert cumcounts[1] == 4

def test_qsc_r1_update_mcm_samples_missing_depth_s4_63():
    samples = np.array([0, 1])
    mcm_samples = {}
    cumcounts = [0, 0]
    out_samples, out_counts = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    assert out_samples == {}
    assert out_counts == [0, 0]

def test_qsc_r1_update_mcm_samples_none_value_s4_64():
    samples = np.array([0, 1])
    mcm_samples = {1: None}
    cumcounts = [0, 0]
    out_samples, out_counts = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    assert out_samples == {1: None}

def test_qsc_r1_update_mcm_samples_multiple_depths_s4_65():
    samples = np.array([0, 1, 1, 0])
    mcm_samples = {1: np.zeros(4, dtype=int), 2: np.zeros(4, dtype=int)}
    cumcounts = [0, 0, 0]
    mcm_samples, cumcounts = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    np.testing.assert_array_equal(mcm_samples[1], np.array([0, 0, 1, 1]))
    assert cumcounts[1] == 4
    np.testing.assert_array_equal(mcm_samples[2], np.zeros(4, dtype=int))
    assert cumcounts[2] == 0

def test_qsc_r1_variance_transform_no_variance_s4_66():
    circuit = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])
    (new_circuit,), post = variance_transform(circuit)
    assert len(new_circuit.measurements) == 1
    assert isinstance(new_circuit.measurements[0], qml.measurements.ExpectationMP)

def test_qsc_r1_variance_transform_with_variance_s4_67():
    circuit = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.var(qml.PauliZ(0))])
    (new_circuit,), post = variance_transform(circuit)
    assert len(new_circuit.measurements) == 2
    result = post(((1.0, 0.0),))
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_variance_transform_mixed_measurements_s4_68():
    circuit = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0)), qml.var(qml.PauliX(0))])
    (new_circuit,), post = variance_transform(circuit)
    assert len(new_circuit.measurements) == 3
    result = post(((0.0, 1.0, 1.0),))
    np.testing.assert_allclose(result[0], 0.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result[1], 0.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_variance_transform_with_mcm_s4_69():
    mcm = qml.measure(0)
    circuit = qml.tape.QuantumScript([qml.Hadamard(0), mcm], [qml.var(mcm)])
    (new_circuit,), post = variance_transform(circuit)
    assert len(new_circuit.measurements) == 2

def test_qsc_r1_measurement_with_no_shots_expval_s4_70():
    m = qml.expval(qml.PauliZ(0))
    result = measurement_with_no_shots(m)
    assert np.isnan(result)

def test_qsc_r1_measurement_with_no_shots_probs_s4_71():
    m = qml.probs(wires=[0, 1])
    result = measurement_with_no_shots(m)
    assert result.shape == (4,)
    assert np.all(np.isnan(result))

def test_qsc_r1_measurement_with_no_shots_probs_single_wire_s4_72():
    m = qml.probs(wires=[0])
    result = measurement_with_no_shots(m)
    assert result.shape == (2,)
    assert np.all(np.isnan(result))

def test_qsc_r1_combine_measurements_core_counts_s4_73():
    m = qml.counts(wires=[0])
    measures = {0: (0.5, {0: 3, 1: 2}), 1: (0.5, {0: 1, 1: 4})}
    result = combine_measurements_core(m, measures)
    assert result == {0: 4, 1: 6}

def test_qsc_r1_combine_measurements_core_expval_s4_74():
    m = qml.expval(qml.PauliZ(0))
    measures = {0: (0.5, 1.0), 1: (0.5, -1.0)}
    result = combine_measurements_core(m, measures)
    np.testing.assert_allclose(result, 0.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_combine_measurements_core_expval_weighted_s4_75():
    m = qml.expval(qml.PauliZ(0))
    measures = {0: (0.3, 1.0), 1: (0.7, -1.0)}
    result = combine_measurements_core(m, measures)
    np.testing.assert_allclose(result, -0.4, rtol=1e-10, atol=1e-12)

def test_qsc_r1_combine_measurements_core_probs_s4_76():
    m = qml.probs(wires=[0])
    measures = {0: (0.5, np.array([1.0, 0.0])), 1: (0.5, np.array([0.0, 1.0]))}
    result = combine_measurements_core(m, measures)
    np.testing.assert_allclose(result, np.array([0.5, 0.5]), rtol=1e-10, atol=1e-12)

def test_qsc_r1_combine_measurements_core_samples_s4_77():
    m = qml.sample(wires=[0])
    measures = {0: (0.5, np.array([0, 0])), 1: (0.5, np.array([1, 1]))}
    result = combine_measurements_core(m, measures)
    np.testing.assert_array_equal(result, np.array([0, 0, 1, 1]))

def test_qsc_r1_combine_measurements_core_unsupported_raises_s4_78():
    m = qml.var(qml.PauliZ(0))
    with pytest.raises(TypeError, match='Native mid-circuit measurement mode does not support'):
        combine_measurements_core(m, {})

def test_qsc_r1_combine_measurements_empty_results_s4_79():
    m = qml.expval(qml.PauliZ(0))
    out = combine_measurements([m], [], {})
    assert np.isnan(out)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.simulate import TreeTraversalStack, _FlexShots, _postselection_postprocess, get_final_state, measure_final_state, simulate, simulate_one_shot_native_mcm, simulate_tree_mcm, split_circuit_at_mcms, prepend_state_prep, insert_mcms, get_measurement_dicts, branch_state, samples_to_counts, counts_to_probs, prune_mcm_samples, update_mcm_samples, variance_transform, measurement_with_no_shots, combine_measurements, combine_measurements_core

def test_qsc_r2_insert_mcms_returns_early_no_mv_s5_1():
    ops = [qml.Hadamard(0)]
    meas = [qml.expval(qml.PauliZ(0))]
    circuit = qml.tape.QuantumScript(ops, meas, shots=None)
    results = [0.5]
    out = insert_mcms(circuit, results, {})
    assert out is results
