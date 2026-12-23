# === Segment 0 ===
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph
from pennylane.wires import Wires

def test_serialize_with_operations_and_observables_s0_1():
    """Execute all lines of CircuitGraph.serialize, including both branches of
    the observable handling (obs is mp vs obs is not mp)."""
    ops = [qml.RX(0.5, wires=0), qml.CNOT(wires=[0, 1])]
    obs = [qml.expval(qml.PauliZ(0)), qml.probs(wires=[0, 1])]
    wires = Wires([0, 1])
    graph = CircuitGraph(ops, obs, wires)
    result = graph.serialize()
    assert 'RX' in result
    assert '!0.5!' in result
    assert 'CNOT' in result
    assert '[0, 1]' in result
    assert '|||' in result
    assert 'ExpectationMP' in result
    assert 'PauliZ' in result
    assert '[0]' in result
    assert 'ProbabilityMP' in result
    assert 'Identity' in result
    assert '[0, 1]' in result
    expected = 'RX!0.5![0]CNOT[0, 1]|||ExpectationMP!PauliZ[0]ProbabilityMP!Identity[0, 1]'
    assert result == expected

def test_serialize_observable_with_parameters_s0_2():
    """Execute the branch where an observable has data (parameters) to serialize."""
    ops = [qml.Hadamard(wires=0)]
    obs = [qml.expval(qml.Hermitian([[1, 0], [0, -1]], wires=0))]
    wires = Wires([0])
    graph = CircuitGraph(ops, obs, wires)
    result = graph.serialize()
    assert 'Hadamard' in result
    assert '|||' in result
    assert 'ExpectationMP' in result
    assert 'Hermitian' in result
    assert '!' in result
    assert '[0]' in result

def test_serialize_empty_operations_and_observables_s0_3():
    """Execute serialize with no operations and no observables."""
    graph = CircuitGraph([], [], Wires([0]))
    result = graph.serialize()
    assert result == '|||'

def test_serialize_observable_is_mp_identity_branch_s0_4():
    """Explicitly exercise the branch where obs is mp (no observable attached),
    so data=[] and name='Identity'."""
    ops = []
    obs = [qml.probs(wires=[0])]
    wires = Wires([0])
    graph = CircuitGraph(ops, obs, wires)
    result = graph.serialize()
    assert result == '|||ProbabilityMP!Identity[0]'

# === Segment 1 ===
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph
from pennylane.queuing import WrappedObj
from pennylane.wires import Wires

def test_update_node_replaces_operation_and_queue_s1_1():
    """Test that update_node replaces an operation in _operations and _queue."""
    op1 = qml.PauliX(0)
    op2 = qml.PauliY(1)
    obs = qml.PauliZ(0)
    graph = CircuitGraph([op1, op2], [obs], Wires([0, 1]))
    new_op = qml.Hadamard(0)
    assert graph._operations[0] is op1
    assert graph._queue[0] is op1
    assert WrappedObj(op1) in graph._inds_for_objs
    graph.update_node(op1, new_op)
    assert graph._operations[0] is new_op
    assert graph._queue[0] is new_op
    assert graph._operations[1] is op2
    assert graph._queue[1] is op2
    assert graph._queue[2] is obs
    assert WrappedObj(new_op) in graph._inds_for_objs
    assert WrappedObj(op1) not in graph._inds_for_objs
    assert graph._inds_for_objs[WrappedObj(new_op)] == graph._inds_for_objs[WrappedObj(new_op)]

def test_update_node_replaces_observable_and_queue_s1_2():
    """Test that update_node replaces an observable in _observables and _queue."""
    op = qml.PauliX(0)
    obs1 = qml.PauliZ(0)
    obs2 = qml.PauliZ(1)
    graph = CircuitGraph([op], [obs1, obs2], Wires([0, 1]))
    new_obs = qml.PauliY(0)
    assert graph._observables[0] is obs1
    assert graph._queue[1] is obs1
    graph.update_node(obs1, new_obs)
    assert graph._observables[0] is new_obs
    assert graph._queue[1] is new_obs
    assert graph._observables[1] is obs2
    assert graph._queue[2] is obs2
    assert graph._queue[0] is op
    assert WrappedObj(new_obs) in graph._inds_for_objs
    assert WrappedObj(obs1) not in graph._inds_for_objs

def test_update_node_raises_on_wire_mismatch_s1_3():
    """Test that update_node raises ValueError when wires differ."""
    op = qml.PauliX(0)
    graph = CircuitGraph([op], [], Wires([0, 1]))
    new_op = qml.PauliX(1)
    with pytest.raises(ValueError, match='must act on the same wires'):
        graph.update_node(op, new_op)
    assert graph._operations[0] is op
    assert graph._queue[0] is op
    assert WrappedObj(op) in graph._inds_for_objs
    assert WrappedObj(new_op) not in graph._inds_for_objs

def test_update_node_no_match_leaves_other_entries_s1_4():
    """Test update_node when old is not present in operations/observables/queue."""
    op1 = qml.PauliX(0)
    op2 = qml.PauliY(1)
    graph = CircuitGraph([op1, op2], [], Wires([0, 1]))
    old_not_in_graph = qml.PauliZ(0)
    new_op = qml.Hadamard(0)
    graph._inds_for_objs[WrappedObj(old_not_in_graph)] = [99]
    graph.update_node(old_not_in_graph, new_op)
    assert graph._operations[0] is op1
    assert graph._operations[1] is op2
    assert graph._queue[0] is op1
    assert graph._queue[1] is op2
    assert WrappedObj(new_op) in graph._inds_for_objs
    assert WrappedObj(old_not_in_graph) not in graph._inds_for_objs

# === Segment 2 ===
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph
from pennylane.wires import Wires

def _make_graph():
    ops = [qml.PauliX(0), qml.PauliY(0), qml.PauliZ(1), qml.CNOT(wires=[0, 1])]
    obs = [qml.expval(qml.PauliZ(0))]
    return CircuitGraph(ops, obs, Wires([0, 1]))

def test_ancestors_raises_for_single_operator_s2_1():
    graph = _make_graph()
    op = graph.operations[0]
    with pytest.raises(ValueError, match='accepts an iterable'):
        graph.ancestors(op)

def test_ancestors_raises_for_single_measurement_s2_2():
    graph = _make_graph()
    meas = graph.observables[0]
    with pytest.raises(ValueError, match='accepts an iterable'):
        graph.ancestors(meas)

def test_ancestors_raises_for_duplicate_operator_s2_3():
    op = qml.PauliX(0)
    ops = [op, op]
    graph = CircuitGraph(ops, [], Wires([0]))
    with pytest.raises(ValueError, match='occurs multiple times'):
        graph.ancestors([op])

def test_ancestors_returns_ancestors_unsorted_s2_4():
    graph = _make_graph()
    cnot = graph.operations[3]
    result = graph.ancestors([cnot])
    assert set(result) == {graph.operations[0], graph.operations[1], graph.operations[2]}
    assert len(result) == 3

def test_ancestors_returns_ancestors_sorted_s2_5():
    graph = _make_graph()
    cnot = graph.operations[3]
    result = graph.ancestors([cnot], sort=True)
    assert result == [graph.operations[0], graph.operations[1], graph.operations[2]]

def test_ancestors_multiple_ops_union_s2_6():
    graph = _make_graph()
    op1 = graph.operations[1]
    op2 = graph.operations[2]
    result = graph.ancestors([op1, op2], sort=True)
    assert result == [graph.operations[0]]

def test_ancestors_no_ancestors_s2_7():
    graph = _make_graph()
    first = graph.operations[0]
    result = graph.ancestors([first])
    assert result == []

# === Segment 3 ===
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph
from pennylane.wires import Wires

def _make_graph_s3():
    ops = [qml.PauliX(0), qml.PauliY(0), qml.PauliZ(1), qml.Hadamard(0)]
    obs = [qml.expval(qml.PauliZ(0))]
    return CircuitGraph(ops, obs, Wires([0, 1]))

def test_descendants_raises_for_single_operator_s3_1():
    graph = _make_graph_s3()
    op = graph.operations[0]
    with pytest.raises(ValueError, match='accepts an iterable'):
        graph.descendants(op)

def test_descendants_raises_for_single_measurement_s3_2():
    graph = _make_graph_s3()
    obs = graph.observables[0]
    with pytest.raises(ValueError, match='accepts an iterable'):
        graph.descendants(obs)

def test_descendants_raises_for_duplicate_operator_s3_3():
    op = qml.PauliX(0)
    ops = [op, op]
    graph = CircuitGraph(ops, [], Wires([0]))
    with pytest.raises(ValueError, match='occurs multiple times'):
        graph.descendants([op])

def test_descendants_unsorted_s3_4():
    graph = _make_graph_s3()
    op = graph.operations[0]
    result = graph.descendants([op])
    assert set(result) == {graph.operations[1], graph.operations[3], graph.observables[0]}
    assert len(result) == 3

def test_descendants_sorted_s3_5():
    graph = _make_graph_s3()
    op = graph.operations[0]
    result = graph.descendants([op], sort=True)
    expected = [graph.operations[1], graph.operations[3], graph.observables[0]]
    assert result == expected

def test_descendants_multiple_ops_s3_6():
    graph = _make_graph_s3()
    ops = [graph.operations[0], graph.operations[2]]
    result = graph.descendants(ops)
    assert set(result) == {graph.operations[1], graph.operations[3], graph.observables[0]}

def test_descendants_empty_iterable_s3_7():
    graph = _make_graph_s3()
    assert graph.descendants([]) == []
    assert graph.descendants([], sort=True) == []

# === Segment 4 ===
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph, Layer
from pennylane.wires import Wires

def test_parametrized_layers_empty_par_info_s4_1():
    """parametrized_layers with empty par_info returns a single empty layer."""
    ops = [qml.RX(0.1, wires=0)]
    graph = CircuitGraph(ops, [], Wires([0]), par_info=[], trainable_params=set())
    layers = graph.parametrized_layers
    assert len(layers) == 1
    assert layers[0] == Layer([], [], [])

def test_parametrized_layers_no_trainable_params_s4_2():
    """parametrized_layers with no trainable params returns a single empty layer."""
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0, 'par_idx': 0}, {'op': ops[1], 'op_idx': 1, 'par_idx': 0}]
    graph = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params=set())
    layers = graph.parametrized_layers
    assert len(layers) == 1
    assert layers[0] == Layer([], [], [])

def test_parametrized_layers_single_layer_s4_3():
    """parametrized_layers with independent trainable params on different wires."""
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=1)]
    par_info = [{'op': ops[0], 'op_idx': 0, 'par_idx': 0}, {'op': ops[1], 'op_idx': 1, 'par_idx': 0}]
    graph = CircuitGraph(ops, [], Wires([0, 1]), par_info=par_info, trainable_params={0, 1})
    layers = graph.parametrized_layers
    assert len(layers) == 1
    assert layers[0].ops == ops
    assert layers[0].ops_inds == [0, 1]
    assert layers[0].param_inds == [0, 1]

def test_parametrized_layers_multiple_layers_s4_4():
    """parametrized_layers splits into multiple layers when ops depend on each other."""
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0, 'par_idx': 0}, {'op': ops[1], 'op_idx': 1, 'par_idx': 0}]
    graph = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params={0, 1})
    layers = graph.parametrized_layers
    assert len(layers) == 2
    assert layers[0].ops == [ops[0]]
    assert layers[0].ops_inds == [0]
    assert layers[0].param_inds == [0]
    assert layers[1].ops == [ops[1]]
    assert layers[1].ops_inds == [1]
    assert layers[1].param_inds == [1]

def test_parametrized_layers_mixed_trainable_and_non_trainable_s4_5():
    """parametrized_layers skips non-trainable params but still layers trainable ones."""
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=0), qml.RZ(0.3, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0, 'par_idx': 0}, {'op': ops[1], 'op_idx': 1, 'par_idx': 0}, {'op': ops[2], 'op_idx': 2, 'par_idx': 0}]
    graph = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params={0, 2})
    layers = graph.parametrized_layers
    assert len(layers) == 2
    assert layers[0].ops == [ops[0]]
    assert layers[0].ops_inds == [0]
    assert layers[0].param_inds == [0]
    assert layers[1].ops == [ops[2]]
    assert layers[1].ops_inds == [2]
    assert layers[1].param_inds == [2]

def test_parametrized_layers_dependency_chain_s4_6():
    """parametrized_layers creates a new layer for each dependent op in a chain."""
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=0), qml.RZ(0.3, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0, 'par_idx': 0}, {'op': ops[1], 'op_idx': 1, 'par_idx': 0}, {'op': ops[2], 'op_idx': 2, 'par_idx': 0}]
    graph = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params={0, 1, 2})
    layers = graph.parametrized_layers
    assert len(layers) == 3
    for i, layer in enumerate(layers):
        assert layer.ops == [ops[i]]
        assert layer.ops_inds == [i]
        assert layer.param_inds == [i]

def test_parametrized_layers_parallel_then_dependent_s4_7():
    """parametrized_layers groups parallel ops then starts a new layer for dependent op."""
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=1), qml.CNOT(wires=[0, 1]), qml.RZ(0.3, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0, 'par_idx': 0}, {'op': ops[1], 'op_idx': 1, 'par_idx': 0}, {'op': ops[3], 'op_idx': 3, 'par_idx': 0}]
    graph = CircuitGraph(ops, [], Wires([0, 1]), par_info=par_info, trainable_params={0, 1, 2})
    layers = graph.parametrized_layers
    assert len(layers) == 2
    assert layers[0].ops == [ops[0], ops[1]]
    assert layers[0].ops_inds == [0, 1]
    assert layers[0].param_inds == [0, 1]
    assert layers[1].ops == [ops[3]]
    assert layers[1].ops_inds == [3]
    assert layers[1].param_inds == [2]

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph
from pennylane.wires import Wires

def test_max_simultaneous_measurements_single_observable_s5_1():
    """Test max_simultaneous_measurements with a single observable on one wire."""
    obs = [qml.expval(qml.X(0))]
    graph = CircuitGraph(ops=[], obs=obs, wires=Wires([0, 1, 2]))
    assert graph.max_simultaneous_measurements == 1

def test_max_simultaneous_measurements_multiple_on_same_wire_s5_2():
    """Test max_simultaneous_measurements when multiple measurements act on the same wire."""
    obs = [qml.expval(qml.X(0)), qml.probs(wires=0)]
    graph = CircuitGraph(ops=[], obs=obs, wires=Wires([0, 1, 2]))
    assert graph.max_simultaneous_measurements == 2

def test_max_simultaneous_measurements_multiple_wires_s5_3():
    """Test max_simultaneous_measurements with measurements spread across wires."""
    obs = [qml.expval(qml.X(0)), qml.expval(qml.Y(0)), qml.expval(qml.Z(1))]
    graph = CircuitGraph(ops=[], obs=obs, wires=Wires([0, 1, 2]))
    assert graph.max_simultaneous_measurements == 2

def test_max_simultaneous_measurements_empty_observables_s5_4():
    """Test max_simultaneous_measurements returns 1 when there are no observables (e.g. qml.state())."""
    graph = CircuitGraph(ops=[], obs=[], wires=Wires([0, 1, 2]))
    assert graph.max_simultaneous_measurements == 1

def test_max_simultaneous_measurements_state_measurement_s5_5():
    """Test max_simultaneous_measurements with a state measurement (empty wires)."""
    obs = [qml.state()]
    graph = CircuitGraph(ops=[], obs=obs, wires=Wires([0, 1, 2]))
    assert graph.max_simultaneous_measurements == 1

def test_max_simultaneous_measurements_cached_property_s5_6():
    """Test that max_simultaneous_measurements is cached after first access."""
    obs = [qml.expval(qml.X(0)), qml.probs(wires=0)]
    graph = CircuitGraph(ops=[], obs=obs, wires=Wires([0, 1, 2]))
    first = graph.max_simultaneous_measurements
    second = graph.max_simultaneous_measurements
    assert first == second == 2
    assert 'max_simultaneous_measurements' in graph.__dict__

def test_max_simultaneous_measurements_with_operations_s5_7():
    """Test max_simultaneous_measurements with operations and observables present."""
    ops = [qml.Hadamard(0), qml.CNOT(wires=[0, 1])]
    obs = [qml.expval(qml.Z(0)), qml.expval(qml.Z(1)), qml.probs(wires=0)]
    graph = CircuitGraph(ops=ops, obs=obs, wires=Wires([0, 1, 2]))
    assert graph.max_simultaneous_measurements == 2

def test_max_simultaneous_measurements_multi_wire_observable_s5_8():
    """Test max_simultaneous_measurements with a multi-wire observable."""
    obs = [qml.expval(qml.X(0) @ qml.X(1)), qml.expval(qml.Z(0))]
    graph = CircuitGraph(ops=[], obs=obs, wires=Wires([0, 1, 2]))
    assert graph.max_simultaneous_measurements == 2

# === Segment 6 ===
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph
from pennylane.wires import Wires

def test_circuit_graph_str_with_operations_and_observables_s6_1():
    """Test __str__ executes all lines including operations and observables."""
    ops = [qml.PauliX(0), qml.PauliY(1)]
    obs = [qml.PauliZ(0), qml.PauliZ(1)]
    wires = Wires([0, 1])
    graph = CircuitGraph(ops, obs, wires)
    result = str(graph)
    assert 'Operations\n==========\n' in result
    assert 'Observables\n===========\n' in result
    assert repr(ops[0]) in result
    assert repr(ops[1]) in result
    assert repr(obs[0]) in result
    assert repr(obs[1]) in result
    assert result.endswith('\n')

def test_circuit_graph_str_empty_operations_and_observables_s6_2():
    """Test __str__ with empty operations and observables lists."""
    ops = []
    obs = []
    wires = Wires([0])
    graph = CircuitGraph(ops, obs, wires)
    result = str(graph)
    assert result == 'Operations\n==========\n\n\nObservables\n===========\n\n'

def test_circuit_graph_str_only_operations_s6_3():
    """Test __str__ with operations but no observables."""
    ops = [qml.PauliX(0)]
    obs = []
    wires = Wires([0])
    graph = CircuitGraph(ops, obs, wires)
    result = str(graph)
    assert 'Operations\n==========\n' in result
    assert repr(ops[0]) in result
    assert 'Observables\n===========\n' in result
    assert result.endswith('\n')

def test_circuit_graph_str_only_observables_s6_4():
    """Test __str__ with observables but no operations."""
    ops = []
    obs = [qml.PauliZ(0)]
    wires = Wires([0])
    graph = CircuitGraph(ops, obs, wires)
    result = str(graph)
    assert 'Operations\n==========\n' in result
    assert 'Observables\n===========\n' in result
    assert repr(obs[0]) in result
    assert result.endswith('\n')

# === Segment 7 ===
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph

def test_ancestors_of_indexes_sort_true_s7_1():
    """Test that ancestors_of_indexes with sort=True executes the sorting branch (line 277)."""
    ops = [qml.PauliX(0), qml.PauliY(0), qml.PauliZ(0)]
    wires = qml.wires.Wires([0])
    graph = CircuitGraph(ops, [], wires)
    result = graph.ancestors_of_indexes([2], sort=True)
    assert result == [ops[0], ops[1]]
    assert len(result) == 2

def test_ancestors_of_indexes_sort_false_s7_2():
    """Test that ancestors_of_indexes with sort=False returns ancestors without sorting."""
    ops = [qml.PauliX(0), qml.PauliY(0), qml.PauliZ(0)]
    wires = qml.wires.Wires([0])
    graph = CircuitGraph(ops, [], wires)
    result = graph.ancestors_of_indexes([2], sort=False)
    assert set(result) == {ops[0], ops[1]}
    assert len(result) == 2

def test_ancestors_of_indexes_sort_true_multiple_indexes_s7_3():
    """Test ancestors_of_indexes with sort=True and multiple indexes."""
    ops = [qml.PauliX(0), qml.PauliY(0), qml.PauliZ(0), qml.Hadamard(0)]
    wires = qml.wires.Wires([0])
    graph = CircuitGraph(ops, [], wires)
    result = graph.ancestors_of_indexes([3], sort=True)
    assert result == [ops[0], ops[1], ops[2]]
    assert len(result) == 3

def test_ancestors_of_indexes_sort_true_no_ancestors_s7_4():
    """Test ancestors_of_indexes with sort=True when there are no ancestors."""
    ops = [qml.PauliX(0)]
    wires = qml.wires.Wires([0])
    graph = CircuitGraph(ops, [], wires)
    result = graph.ancestors_of_indexes([0], sort=True)
    assert result == []

# === Segment 8 ===
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph
from pennylane.wires import Wires

def _build_graph():
    """Build a simple circuit graph with a chain of operations on one wire."""
    ops = [qml.PauliX(0), qml.PauliY(0), qml.PauliZ(0)]
    obs = []
    wires = Wires([0])
    return CircuitGraph(ops, obs, wires)

def test_descendants_of_indexes_unsorted_s8_1():
    """Test descendants_of_indexes with sort=False (default)."""
    graph = _build_graph()
    result = graph.descendants_of_indexes([0])
    assert len(result) == 2
    assert set(result) == {graph._queue[1], graph._queue[2]}
    result = graph.descendants_of_indexes([1])
    assert result == [graph._queue[2]]
    result = graph.descendants_of_indexes([2])
    assert result == []

def test_descendants_of_indexes_sorted_s8_2():
    """Test descendants_of_indexes with sort=True."""
    graph = _build_graph()
    result = graph.descendants_of_indexes([0], sort=True)
    assert result == [graph._queue[1], graph._queue[2]]
    result = graph.descendants_of_indexes([1], sort=True)
    assert result == [graph._queue[2]]
    result = graph.descendants_of_indexes([2], sort=True)
    assert result == []

def test_descendants_of_indexes_multiple_indexes_s8_3():
    """Test descendants_of_indexes with multiple input indexes."""
    graph = _build_graph()
    result = graph.descendants_of_indexes([0, 1], sort=True)
    assert result == [graph._queue[1], graph._queue[2]]
    result = graph.descendants_of_indexes([0, 1], sort=False)
    assert set(result) == {graph._queue[1], graph._queue[2]}

def test_descendants_of_indexes_empty_indexes_s8_4():
    """Test descendants_of_indexes with an empty list of indexes."""
    graph = _build_graph()
    assert graph.descendants_of_indexes([]) == []
    assert graph.descendants_of_indexes([], sort=True) == []

# === Segment 9 ===
import pytest
from pennylane.circuit_graph import CircuitGraph, LayerData
from pennylane.operation import Operation
from pennylane.wires import Wires

class _DummyOp(Operation):
    num_wires = 1
    num_params = 1

    def __init__(self, param, wires):
        super().__init__(param, wires=wires)

def test_iterate_parametrized_layers_yields_layer_data_s9_1():
    """Execute lines 388-391: iterate_parametrized_layers yields LayerData."""
    op0 = _DummyOp(0.1, wires=Wires(0))
    op1 = _DummyOp(0.2, wires=Wires(0))
    op2 = _DummyOp(0.3, wires=Wires(0))
    ops = [op0, op1, op2]
    par_info = [{'op': op0, 'op_idx': 0, 'p_idx': 0}, {'op': op1, 'op_idx': 1, 'p_idx': 0}, {'op': op2, 'op_idx': 2, 'p_idx': 0}]
    trainable_params = {0, 1, 2}
    graph = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params=trainable_params)
    layers = list(graph.iterate_parametrized_layers())
    assert len(layers) == len(graph.parametrized_layers)
    assert len(layers) > 0
    for layer in layers:
        assert isinstance(layer, LayerData)
        assert isinstance(layer.pre_ops, list)
        assert isinstance(layer.post_ops, list)
        assert isinstance(layer.ops, list)
        assert isinstance(layer.param_inds, tuple)
    assert layers[0].pre_ops == []
    assert layers[-1].post_ops == []
    all_ops = [op for layer in layers for op in layer.ops]
    assert all_ops == ops
    all_param_inds = [p for layer in layers for p in layer.param_inds]
    assert sorted(all_param_inds) == [0, 1, 2]

def test_iterate_parametrized_layers_empty_when_no_trainable_params_s9_2():
    """iterate_parametrized_layers yields a single empty LayerData when there are no trainable params."""
    op0 = _DummyOp(0.1, wires=Wires(0))
    par_info = [{'op': op0, 'op_idx': 0, 'p_idx': 0}]
    graph = CircuitGraph([op0], [], Wires([0]), par_info=par_info, trainable_params=set())
    layers = list(graph.iterate_parametrized_layers())
    assert len(layers) == 1
    assert isinstance(layers[0], LayerData)
    assert layers[0].pre_ops == []
    assert layers[0].ops == []
    assert layers[0].param_inds == ()
    assert layers[0].post_ops == []
