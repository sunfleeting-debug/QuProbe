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
from pennylane.devices.qubit.simulate import TreeTraversalStack, _FlexShots, _postselection_postprocess, get_final_state, measure_final_state, simulate, simulate_one_shot_native_mcm, split_circuit_at_mcms, prepend_state_prep, insert_mcms, get_measurement_dicts, branch_state, samples_to_counts, counts_to_probs, prune_mcm_samples, update_mcm_samples, variance_transform, measurement_with_no_shots, combine_measurements, combine_measurements_core

def test_qsc_r1_tree_traversal_stack_full_lifecycle_s4_1():
    """Exercise all stack methods with concrete values, not just None checks."""
    stack = TreeTraversalStack(3)
    assert stack.any_is_empty(0) is True
    assert stack.is_full(0) is False
    stack.results_0[0] = 'r0'
    assert stack.any_is_empty(0) is True
    assert stack.is_full(0) is False
    stack.results_1[0] = 'r1'
    assert stack.any_is_empty(0) is False
    assert stack.is_full(0) is True
    stack.counts[0] = {0: 3, 1: 7}
    stack.probs[0] = {0: 0.3, 1: 0.7}
    stack.states[0] = np.array([1.0, 0.0])
    stack.prune(0)
    assert stack.counts[0] is None
    assert stack.probs[0] is None
    assert stack.results_0[0] is None
    assert stack.results_1[0] is None
    assert stack.states[0] is None
    assert stack.any_is_empty(0) is True
    assert stack.is_full(0) is False
    assert stack.any_is_empty(1) is True

def test_qsc_r1_tree_traversal_stack_independent_depths_s4_2():
    stack = TreeTraversalStack(2)
    stack.results_0[0] = 1
    stack.results_1[0] = 2
    stack.results_0[1] = 3
    assert stack.is_full(0) is True
    assert stack.is_full(1) is False
    assert stack.any_is_empty(1) is True
    stack.prune(0)
    assert stack.is_full(0) is False
    assert stack.results_0[1] == 3

def test_qsc_r1_flex_shots_int_and_zero_s4_3():
    s = _FlexShots(0)
    assert s.total_shots == 0
    assert s.shot_vector == (qml.measurements.ShotCopies(0, 1),)
    s2 = _FlexShots(5)
    assert s2.total_shots == 5
    s3 = _FlexShots([(3, 2), (7, 1)])
    assert s3.total_shots == 13

def test_qsc_r1_flex_shots_copy_constructor_s4_4():
    s = _FlexShots(4)
    s2 = _FlexShots(s)
    assert s2.total_shots == 4

def test_qsc_r1_postselection_postprocess_normalizes_complex_state_s4_5():
    psi = np.array([1.0 + 1j, 1.0 - 1j], dtype=complex)
    state, shots = _postselection_postprocess(psi, False, None)
    np.testing.assert_allclose(state, psi / 2.0, rtol=1e-12, atol=1e-12)
    assert shots is None
    np.testing.assert_allclose(np.linalg.norm(state), 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_postselection_postprocess_batched_raises_s4_6():
    psi = np.zeros((2, 4), dtype=complex)
    with pytest.raises(ValueError, match='Cannot postselect on circuits with broadcasting'):
        _postselection_postprocess(psi, True, None)

def test_qsc_r1_postselection_postprocess_with_shots_fill_mode_s4_7():
    psi = np.array([1.0, 0.0], dtype=complex)
    shots = qml.measurements.Shots(10)
    state, new_shots = _postselection_postprocess(psi, False, shots, postselect_mode='fill-shots')
    np.testing.assert_allclose(state, psi, rtol=1e-12, atol=1e-12)
    assert new_shots.total_shots == 10

def test_qsc_r1_postselection_postprocess_with_shots_binomial_s4_8():
    psi = np.array([0.5, 0.0], dtype=complex)
    shots = qml.measurements.Shots(100)
    rng = np.random.default_rng(42)
    state, new_shots = _postselection_postprocess(psi, False, shots, rng=rng)
    np.testing.assert_allclose(state, psi / 0.5, rtol=1e-12, atol=1e-12)
    assert new_shots.total_shots <= 100

def test_qsc_r1_get_final_state_complex_phase_rotation_s4_9():
    """Apply RZ(pi/3) to |+> and check exact complex amplitudes."""
    ops = [qml.Hadamard(0), qml.RZ(np.pi / 3, wires=0)]
    circuit = qml.tape.QuantumScript(ops, [qml.state()])
    state, batched = get_final_state(circuit)
    expected = np.array([np.exp(-1j * np.pi / 6), np.exp(1j * np.pi / 6)], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(state, expected, rtol=1e-07, atol=1e-07)

def test_qsc_r1_get_final_state_with_stateprep_s4_10():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    ops = [qml.StatePrep(psi, wires=0)]
    circuit = qml.tape.QuantumScript(ops, [qml.state()])
    state, batched = get_final_state(circuit)
    assert batched is False
    np.testing.assert_allclose(state, psi, rtol=1e-07, atol=1e-07)

def test_qsc_r1_get_final_state_batched_stateprep_s4_11():
    psi = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
    ops = [qml.StatePrep(psi, wires=0)]
    circuit = qml.tape.QuantumScript(ops, [qml.state()])
    state, batched = get_final_state(circuit)
    assert batched is True
    assert state.shape == (2, 2)

def test_qsc_r1_measure_final_state_expval_complex_s4_12():
    """<Z> on |+> = 0; <X> on |+> = 1."""
    psi = np.array([1, 1], dtype=complex) / np.sqrt(2)
    circuit = qml.tape.QuantumScript([], [qml.expval(qml.PauliX(0))])
    res = measure_final_state(circuit, psi, False)
    np.testing.assert_allclose(res, 1.0, rtol=1e-07, atol=1e-07)

def test_qsc_r1_measure_final_state_multiple_measurements_s4_13():
    psi = np.array([1, 1], dtype=complex) / np.sqrt(2)
    circuit = qml.tape.QuantumScript([], [qml.expval(qml.PauliX(0)), qml.expval(qml.PauliZ(0))])
    res = measure_final_state(circuit, psi, False)
    assert isinstance(res, tuple)
    np.testing.assert_allclose(res[0], 1.0, rtol=1e-07, atol=1e-07)
    np.testing.assert_allclose(res[1], 0.0, rtol=1e-07, atol=1e-07)

def test_qsc_r1_measure_final_state_probs_complex_phase_s4_14():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    circuit = qml.tape.QuantumScript([], [qml.probs(wires=0)])
    res = measure_final_state(circuit, psi, False)
    np.testing.assert_allclose(res, [0.36, 0.64], rtol=1e-07, atol=1e-07)

def test_qsc_r1_measure_final_state_mid_measurements_no_shots_raises_s4_15():
    psi = np.array([1, 0], dtype=complex)
    circuit = qml.tape.QuantumScript([], [qml.expval(qml.PauliZ(0))])
    with pytest.raises(TypeError, match='Native mid-circuit measurements'):
        measure_final_state(circuit, psi, False, mid_measurements={})

def test_qsc_r1_measure_final_state_with_shots_s4_16():
    psi = np.array([1, 0], dtype=complex)
    circuit = qml.tape.QuantumScript([], [qml.expval(qml.PauliZ(0))], shots=100)
    res = measure_final_state(circuit, psi, False, rng=42)
    np.testing.assert_allclose(res, 1.0, rtol=1e-07, atol=1e-07)

def test_qsc_r1_simulate_bell_expval_s4_17():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 1.0, rtol=1e-07, atol=1e-07)

def test_qsc_r1_simulate_complex_phase_observable_s4_18():
    """<Y> on RZ(pi/3)|+> should be sin(pi/3)."""
    ops = [qml.Hadamard(0), qml.RZ(np.pi / 3, wires=0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliY(0))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, np.sin(np.pi / 3), rtol=1e-07, atol=1e-07)

def test_qsc_r1_simulate_state_cache_s4_19():
    ops = [qml.Hadamard(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))])
    cache = {}
    res = simulate(circuit, state_cache=cache)
    assert circuit.hash in cache
    np.testing.assert_allclose(cache[circuit.hash], np.array([1, 1]) / np.sqrt(2), rtol=1e-07, atol=1e-07)

def test_qsc_r1_simulate_with_shots_s4_20():
    ops = [qml.Hadamard(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))], shots=200)
    res = simulate(circuit, rng=42)
    assert abs(res) < 0.3

def test_qsc_r1_split_circuit_at_mcms_no_mcm_s4_21():
    ops = [qml.Hadamard(0), qml.PauliX(1)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0))])
    circuits = split_circuit_at_mcms(circuit)
    assert len(circuits) == 1
    assert len(circuits[0].operations) == 2

def test_qsc_r1_prepend_state_prep_already_has_prep_s4_22():
    psi = np.array([1, 0], dtype=complex)
    circuit = qml.tape.QuantumScript([qml.StatePrep(psi, wires=0), qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    new_circuit = prepend_state_prep(circuit, None, None, [0])
    assert len(new_circuit.operations) == 2

def test_qsc_r1_insert_mcms_with_shots_returns_unchanged_s4_23():
    circuit = qml.tape.QuantumScript([], [qml.expval(qml.PauliZ(0))], shots=10)
    results = (1.0,)
    out = insert_mcms(circuit, results, {})
    assert out == results

def test_qsc_r1_insert_mcms_no_mv_returns_unchanged_s4_24():
    circuit = qml.tape.QuantumScript([], [qml.expval(qml.PauliZ(0))])
    results = (1.0,)
    out = insert_mcms(circuit, results, {})
    assert out == results

def test_qsc_r1_get_measurement_dicts_single_measurement_s4_25():
    stack = TreeTraversalStack(2)
    stack.probs[0] = {0: 0.3, 1: 0.7}
    stack.results_0[0] = 1.0
    stack.results_1[0] = 2.0
    measurements = [qml.expval(qml.PauliZ(0))]
    dicts = get_measurement_dicts(measurements, stack, 0)
    assert len(dicts) == 1
    assert dicts[0][0] == (0.3, 1.0)
    assert dicts[0][1] == (0.7, 2.0)

def test_qsc_r1_get_measurement_dicts_multiple_measurements_s4_26():
    stack = TreeTraversalStack(2)
    stack.probs[0] = {0: 0.25, 1: 0.75}
    stack.results_0[0] = (1.0, 2.0)
    stack.results_1[0] = (3.0, 4.0)
    measurements = [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(0))]
    dicts = get_measurement_dicts(measurements, stack, 0)
    assert len(dicts) == 2
    assert dicts[0][0] == (0.25, 1.0)
    assert dicts[0][1] == (0.75, 3.0)
    assert dicts[1][0] == (0.25, 2.0)
    assert dicts[1][1] == (0.75, 4.0)

def test_qsc_r1_branch_state_numpy_collapse_s4_27():
    """Collapse |+> on branch 0 -> |0>."""
    psi = np.array([1, 1], dtype=complex) / np.sqrt(2)
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires(0))
    out = branch_state(psi, 0, mcm)
    np.testing.assert_allclose(out, np.array([1, 0], dtype=complex), rtol=1e-07, atol=1e-07)

def test_qsc_r1_branch_state_numpy_collapse_branch1_s4_28():
    psi = np.array([1, 1], dtype=complex) / np.sqrt(2)
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires(0))
    out = branch_state(psi, 1, mcm)
    np.testing.assert_allclose(out, np.array([0, 1], dtype=complex), rtol=1e-07, atol=1e-07)

def test_qsc_r1_branch_state_complex_amplitudes_s4_29():
    """Collapse complex state on branch 0."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires(0))
    out = branch_state(psi, 0, mcm)
    np.testing.assert_allclose(out, np.array([1, 0], dtype=complex), rtol=1e-07, atol=1e-07)

def test_qsc_r1_branch_state_with_reset_s4_30():
    """Collapse on branch 1 with reset -> |0>."""
    psi = np.array([1, 1], dtype=complex) / np.sqrt(2)
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires(0), reset=True)
    out = branch_state(psi, 1, mcm)
    np.testing.assert_allclose(out, np.array([1, 0], dtype=complex), rtol=1e-07, atol=1e-07)

def test_qsc_r1_samples_to_counts_s4_31():
    samples = np.array([0, 1, 1, 0, 1])
    counts = samples_to_counts(samples)
    assert counts == {0: 2, 1: 3}

def test_qsc_r1_samples_to_counts_all_zeros_s4_32():
    samples = np.array([0, 0, 0])
    counts = samples_to_counts(samples)
    assert counts == {0: 3, 1: 0}

def test_qsc_r1_counts_to_probs_s4_33():
    counts = {0: 2, 1: 3}
    probs = counts_to_probs(counts)
    np.testing.assert_allclose(probs[0], 0.4, rtol=1e-07, atol=1e-07)
    np.testing.assert_allclose(probs[1], 0.6, rtol=1e-07, atol=1e-07)

def test_qsc_r1_counts_to_probs_roundtrip_s4_34():
    samples = np.array([0, 1, 1, 0, 1, 1, 0])
    counts = samples_to_counts(samples)
    probs = counts_to_probs(counts)
    np.testing.assert_allclose(probs[0], 3 / 7, rtol=1e-07, atol=1e-07)
    np.testing.assert_allclose(probs[1], 4 / 7, rtol=1e-07, atol=1e-07)

def test_qsc_r1_prune_mcm_samples_empty_s4_35():
    assert prune_mcm_samples({}) == {}

def test_qsc_r1_prune_mcm_samples_all_none_s4_36():
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires(0))
    out = prune_mcm_samples({mcm: None})
    assert out == {mcm: None}

def test_qsc_r1_prune_mcm_samples_no_postselect_s4_37():
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires(0))
    samples = np.array([0, 1, 0, 1])
    out = prune_mcm_samples({mcm: samples})
    np.testing.assert_array_equal(out[mcm], samples)

def test_qsc_r1_prune_mcm_samples_with_postselect_s4_38():
    mcm = qml.measurements.MidMeasureMP(qml.wires.Wires(0), postselect=1)
    samples = np.array([0, 1, 0, 1, 1])
    out = prune_mcm_samples({mcm: samples})
    np.testing.assert_array_equal(out[mcm], np.array([1, 1, 1]))

def test_qsc_r1_update_mcm_samples_basic_s4_39():
    samples = np.array([0, 1, 1, 0])
    mcm_samples = {0: np.zeros(4, dtype=int)}
    cumcounts = [0]
    out, new_cum = update_mcm_samples(samples, mcm_samples, 0, cumcounts)
    np.testing.assert_array_equal(out[0], np.array([0, 0, 1, 1]))
    assert new_cum[0] == 4

def test_qsc_r1_update_mcm_samples_missing_depth_s4_40():
    samples = np.array([0, 1])
    mcm_samples = {}
    cumcounts = [0]
    out, new_cum = update_mcm_samples(samples, mcm_samples, 0, cumcounts)
    assert out == {}
    assert new_cum == [0]

def test_qsc_r1_update_mcm_samples_none_value_s4_41():
    samples = np.array([0, 1])
    mcm_samples = {0: None}
    cumcounts = [0]
    out, new_cum = update_mcm_samples(samples, mcm_samples, 0, cumcounts)
    assert out == {0: None}

def test_qsc_r1_variance_transform_no_variance_s4_42():
    circuit = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))])
    (new_circuit,), post = variance_transform(circuit)
    assert len(new_circuit.measurements) == 1
    out = post((5.0,))
    assert out == 5.0

def test_qsc_r1_measurement_with_no_shots_probs_s4_43():
    m = qml.probs(wires=[0, 1])
    out = measurement_with_no_shots(m)
    assert out.shape == (4,)
    assert np.all(np.isnan(out))

def test_qsc_r1_measurement_with_no_shots_expval_s4_44():
    m = qml.expval(qml.PauliZ(0))
    out = measurement_with_no_shots(m)
    assert np.isnan(out)

def test_qsc_r1_combine_measurements_core_expval_s4_45():
    m = qml.expval(qml.PauliZ(0))
    measures = {0: (0.5, 1.0), 1: (0.5, -1.0)}
    out = combine_measurements_core(m, measures)
    np.testing.assert_allclose(out, 0.0, rtol=1e-07, atol=1e-07)

def test_qsc_r1_combine_measurements_core_expval_weighted_s4_46():
    m = qml.expval(qml.PauliZ(0))
    measures = {0: (0.25, 1.0), 1: (0.75, -1.0)}
    out = combine_measurements_core(m, measures)
    np.testing.assert_allclose(out, (0.25 * 1.0 + 0.75 * -1.0) / 1.0, rtol=1e-07, atol=1e-07)

def test_qsc_r1_combine_measurements_core_probs_s4_47():
    m = qml.probs(wires=0)
    measures = {0: (0.5, np.array([1.0, 0.0])), 1: (0.5, np.array([0.0, 1.0]))}
    out = combine_measurements_core(m, measures)
    np.testing.assert_allclose(out, np.array([0.5, 0.5]), rtol=1e-07, atol=1e-07)

def test_qsc_r1_combine_measurements_core_counts_s4_48():
    m = qml.counts(wires=0)
    measures = {0: (0.5, {0: 3, 1: 1}), 1: (0.5, {0: 1, 1: 3})}
    out = combine_measurements_core(m, measures)
    assert out == {0: 4, 1: 4}

def test_qsc_r1_combine_measurements_core_samples_s4_49():
    m = qml.sample(wires=0)
    measures = {0: (0.5, np.array([0, 0])), 1: (0.5, np.array([1, 1]))}
    out = combine_measurements_core(m, measures)
    np.testing.assert_array_equal(out, np.array([0, 0, 1, 1]))

def test_qsc_r1_combine_measurements_core_unsupported_raises_s4_50():
    m = qml.var(qml.PauliZ(0))
    with pytest.raises(TypeError, match='Native mid-circuit measurement mode does not support'):
        combine_measurements_core(m, {})

def test_qsc_r1_combine_measurements_empty_results_s4_51():
    m = qml.expval(qml.PauliZ(0))
    out = combine_measurements([m], [], {})
    assert np.isnan(out)

def test_qsc_r1_full_pipeline_complex_phase_s4_52():
    """RZ(pi/3) on |+>, measure <Y> = sin(pi/3)."""
    ops = [qml.Hadamard(0), qml.RZ(np.pi / 3, wires=0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliY(0))])
    state, batched = get_final_state(circuit)
    res = measure_final_state(circuit, state, batched)
    np.testing.assert_allclose(res, np.sin(np.pi / 3), rtol=1e-07, atol=1e-07)

def test_qsc_r1_full_pipeline_entangled_complex_s4_53():
    """Bell state with phase: (|00> + e^{i pi/3}|11>)/sqrt(2)."""
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    ops = [qml.StatePrep(psi, wires=[0, 1])]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 1.0, rtol=1e-07, atol=1e-07)

def test_qsc_r1_full_pipeline_xyx_pauli_s4_54():
    """<X Y X> on |+>|0>|+>."""
    ops = [qml.Hadamard(0), qml.Hadamard(2)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliX(0) @ qml.PauliY(1) @ qml.PauliX(2))])
    res = simulate(circuit)
    np.testing.assert_allclose(res, 0.0, rtol=1e-07, atol=1e-07)

def test_qsc_r1_full_pipeline_noncommuting_observables_s4_55():
    """Measure <X> and <Z> on |+>."""
    ops = [qml.Hadamard(0)]
    circuit = qml.tape.QuantumScript(ops, [qml.expval(qml.PauliX(0)), qml.expval(qml.PauliZ(0))])
    res = simulate(circuit)
    np.testing.assert_allclose(res[0], 1.0, rtol=1e-07, atol=1e-07)
    np.testing.assert_allclose(res[1], 0.0, rtol=1e-07, atol=1e-07)

def test_qsc_r1_full_pipeline_asymmetric_two_qubit_s4_56():
    """Asymmetric 2-qubit state: |00> + |01> + |10> (not symmetric under swap)."""
    psi = np.array([1, 1, 1, 0], dtype=complex) / np.sqrt(3)
    ops = [qml.StatePrep(psi, wires=[0, 1])]
    circuit = qml.tape.QuantumScript(ops, [qml.probs(wires=[0, 1])])
    res = simulate(circuit)
    np.testing.assert_allclose(res, np.abs(psi) ** 2, rtol=1e-07, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.devices.qubit.simulate import TreeTraversalStack, _FlexShots, _postselection_postprocess, get_final_state, measure_final_state, simulate, simulate_one_shot_native_mcm, simulate_tree_mcm, split_circuit_at_mcms, prepend_state_prep, insert_mcms, get_measurement_dicts, branch_state, samples_to_counts, counts_to_probs, prune_mcm_samples, update_mcm_samples, variance_transform, measurement_with_no_shots, combine_measurements, combine_measurements_core

def test_qsc_r2_insert_mcms_no_mv_returns_unchanged_s5_1():
    """insert_mcms with no mv measurements returns results unchanged."""
    ops = [qml.Hadamard(0)]
    measurements = [qml.expval(qml.PauliZ(0))]
    circuit = qml.tape.QuantumScript(ops, measurements, shots=None)
    results = (0.0,)
    mid_measurements = {}
    out = insert_mcms(circuit, results, mid_measurements)
    assert out == results

def test_qsc_r2_tree_mcm_analytic_raises_with_broadcast_s5_2():
    """Broadcasted state with postselection raises ValueError."""
    state = np.zeros((2, 4), dtype=complex)
    with pytest.raises(ValueError, match='Cannot postselect on circuits with broadcasting'):
        _postselection_postprocess(state, True, None)

def test_qsc_r2_measure_final_state_raises_with_mcm_no_shots_s5_3():
    """Native MCM without shots raises TypeError."""
    circuit = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))], shots=None)
    state = np.array([1.0, 0.0], dtype=complex)
    with pytest.raises(TypeError, match='Native mid-circuit measurements are only supported'):
        measure_final_state(circuit, state, False, mid_measurements={})

def test_qsc_r2_combine_measurements_core_unsupported_s5_4():
    """Unsupported measurement type raises TypeError."""
    m = qml.var(qml.PauliZ(0))
    with pytest.raises(TypeError, match='Native mid-circuit measurement mode does not support'):
        combine_measurements_core(m, {0: (0.5, 1.0), 1: (0.5, 1.0)})

def test_qsc_r2_measurement_with_no_shots_probs_s5_5():
    """ProbabilityMP returns NaN array of correct size."""
    m = qml.probs(wires=[0, 1])
    out = measurement_with_no_shots(m)
    assert np.all(np.isnan(out))
    assert out.shape == (4,)

def test_qsc_r2_measurement_with_no_shots_scalar_s5_6():
    """Non-probability measurement returns NaN scalar."""
    m = qml.expval(qml.PauliZ(0))
    out = measurement_with_no_shots(m)
    assert np.isnan(out)

def test_qsc_r2_combine_measurements_no_results_s5_7():
    """No results with non-mv measurement returns NaN."""
    terminal = [qml.expval(qml.PauliZ(0))]
    out = combine_measurements(terminal, [], {})
    assert np.isnan(out)

def test_qsc_r2_samples_to_counts_roundtrip_s5_8():
    """samples_to_counts and counts_to_probs are consistent."""
    samples = np.array([0, 1, 1, 0, 1, 1, 0, 0])
    counts = samples_to_counts(samples)
    assert counts == {0: 4, 1: 4}
    probs = counts_to_probs(counts)
    assert np.allclose(probs[0], 0.5)
    assert np.allclose(probs[1], 0.5)

def test_qsc_r2_prune_mcm_samples_empty_s5_9():
    """prune_mcm_samples with empty dict returns empty dict."""
    assert prune_mcm_samples({}) == {}

def test_qsc_r2_update_mcm_samples_s5_10():
    """update_mcm_samples fills in samples at the given depth."""
    samples = np.array([0, 1, 1, 0])
    mcm_samples = {1: np.zeros(4, dtype=int)}
    cumcounts = [0, 0]
    out, new_cumcounts = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    assert np.array_equal(out[1], np.array([0, 0, 1, 1]))
    assert new_cumcounts[1] == 4

def test_qsc_r2_update_mcm_samples_missing_depth_s5_11():
    """update_mcm_samples with missing depth returns unchanged."""
    samples = np.array([0, 1])
    mcm_samples = {}
    cumcounts = [0, 0]
    out, new_cumcounts = update_mcm_samples(samples, mcm_samples, 1, cumcounts)
    assert out == {}
    assert new_cumcounts == [0, 0]

def test_qsc_r2_variance_transform_skip_s5_12():
    """variance_transform skips when no variance measurements."""
    circuit = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.expval(qml.PauliZ(0))], shots=None)
    (new_circuit,), post = variance_transform(circuit)
    assert new_circuit is circuit
    assert post((0.5,)) == 0.5

def test_qsc_r2_variance_transform_applied_s5_13():
    """variance_transform replaces variance with expval of obs^2 and obs."""
    circuit = qml.tape.QuantumScript([qml.Hadamard(0)], [qml.var(qml.PauliZ(0))], shots=None)
    (new_circuit,), post = variance_transform(circuit)
    assert len(new_circuit.measurements) == 2
    out = post(((1.0, 0.0),))
    assert np.allclose(out, 1.0, atol=1e-06)

def test_qsc_r2_get_measurement_dicts_single_s5_14():
    """get_measurement_dicts with single measurement."""
    stack = TreeTraversalStack(2)
    stack.probs[0] = {0: 0.5, 1: 0.5}
    stack.results_0[0] = 1.0
    stack.results_1[0] = -1.0
    measurements = [qml.expval(qml.PauliZ(0))]
    out = get_measurement_dicts(measurements, stack, 0)
    assert len(out) == 1
    assert out[0][0] == (0.5, 1.0)
    assert out[0][1] == (0.5, -1.0)

def test_qsc_r2_get_measurement_dicts_multiple_s5_15():
    """get_measurement_dicts with multiple measurements."""
    stack = TreeTraversalStack(2)
    stack.probs[0] = {0: 0.5, 1: 0.5}
    stack.results_0[0] = (1.0, 2.0)
    stack.results_1[0] = (-1.0, -2.0)
    measurements = [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(0))]
    out = get_measurement_dicts(measurements, stack, 0)
    assert len(out) == 2
    assert out[0][0] == (0.5, 1.0)
    assert out[1][1] == (0.5, -2.0)

def test_qsc_r2_tree_traversal_stack_operations_s5_16():
    """TreeTraversalStack any_is_empty, is_full, prune."""
    stack = TreeTraversalStack(3)
    assert stack.any_is_empty(0)
    assert not stack.is_full(0)
    stack.results_0[0] = 1.0
    assert stack.any_is_empty(0)
    assert not stack.is_full(0)
    stack.results_1[0] = 2.0
    assert not stack.any_is_empty(0)
    assert stack.is_full(0)
    stack.prune(0)
    assert stack.any_is_empty(0)
    assert stack.counts[0] is None
    assert stack.probs[0] is None
    assert stack.states[0] is None

def test_qsc_r2_flex_shots_int_s5_17():
    """_FlexShots with int."""
    s = _FlexShots(10)
    assert s.total_shots == 10

def test_qsc_r2_flex_shots_zero_s5_18():
    """_FlexShots with zero shots."""
    s = _FlexShots(0)
    assert s.total_shots == 0

def test_qsc_r2_flex_shots_list_s5_19():
    """_FlexShots with list of shots."""
    s = _FlexShots([5, 10])
    assert s.total_shots == 15

def test_qsc_r2_prepend_state_prep_no_state_s5_20():
    """prepend_state_prep with None state creates initial state."""
    circuit = qml.tape.QuantumScript([qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    out = prepend_state_prep(circuit, None, None, [0])
    assert isinstance(out[0], qml.operation.StatePrepBase)

def test_qsc_r2_prepend_state_prep_existing_s5_21():
    """prepend_state_prep with existing StatePrep returns unchanged."""
    circuit = qml.tape.QuantumScript([qml.StatePrep([1.0, 0.0], wires=[0]), qml.PauliX(0)], [qml.expval(qml.PauliZ(0))])
    out = prepend_state_prep(circuit, None, None, [0])
    assert out is circuit
