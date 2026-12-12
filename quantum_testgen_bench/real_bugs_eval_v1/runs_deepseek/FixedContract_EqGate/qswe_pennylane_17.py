# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph, Layer, LayerData, _construct_graph_from_queue, _get_wires
from pennylane.wires import Wires

def _make_graph(ops, obs=None, wires=None):
    obs = obs or []
    if wires is None:
        all_wires = set()
        for o in ops + obs:
            all_wires.update(o.wires.tolist())
        wires = Wires(sorted(all_wires))
    return CircuitGraph(ops, obs, wires)

def test_get_wires_empty_returns_all_wires_s0_1():
    op = qml.Identity(0)
    all_wires = Wires([0, 1, 2])
    assert _get_wires(op, all_wires) == Wires([0])

    class NoWireOp:
        wires = Wires([])
    assert _get_wires(NoWireOp(), all_wires) == all_wires

def test_construct_graph_from_queue_basic_edges_s0_2():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    graph, inds, nodes_on_wires = _construct_graph_from_queue(ops, Wires([0, 1]))
    assert graph.num_nodes() == 3
    assert graph.has_edge(0, 1)
    assert graph.has_edge(1, 2)
    assert not graph.has_edge(0, 2)
    assert nodes_on_wires[0] == [0, 1]
    assert nodes_on_wires[1] == [1, 2]

def test_circuit_graph_basic_properties_s0_3():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    obs = [qml.expval(qml.PauliZ(0))]
    cg = _make_graph(ops, obs)
    assert cg.num_wires == 2
    assert cg.operations == ops
    assert cg.observables == obs
    assert cg.wires == Wires([0, 1])
    assert cg.graph.num_nodes() == 3

def test_circuit_graph_str_and_serialize_s0_4():
    ops = [qml.RX(0.5, wires=0), qml.CNOT([0, 1])]
    obs = [qml.expval(qml.PauliZ(1))]
    cg = _make_graph(ops, obs)
    s = str(cg)
    assert 'Operations' in s
    assert 'Observables' in s
    ser = cg.serialize()
    assert 'RX' in ser
    assert 'CNOT' in ser
    assert '|||' in ser
    assert 'ExpectationMP' in ser
    assert 'PauliZ' in ser
    assert cg.hash == hash(ser)

def test_serialize_identity_observable_s0_5():
    ops = [qml.Hadamard(0)]
    obs = [qml.expval(qml.Identity(0))]
    cg = _make_graph(ops, obs)
    ser = cg.serialize()
    assert 'Identity' in ser

def test_wire_indices_s0_6():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = _make_graph(ops)
    assert cg.wire_indices(0) == [0, 1]
    assert cg.wire_indices(1) == [1, 2]

def test_ancestors_and_descendants_s0_7():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1), qml.PauliY(0)]
    cg = _make_graph(ops)
    anc = cg.ancestors([ops[2]], sort=True)
    assert anc == [ops[0], ops[1]]
    desc = cg.descendants([ops[0]], sort=True)
    assert desc == [ops[1], ops[2], ops[3]]

def test_ancestors_rejects_single_operator_s0_8():
    ops = [qml.Hadamard(0)]
    cg = _make_graph(ops)
    with pytest.raises(ValueError, match='accepts an iterable'):
        cg.ancestors(ops[0])

def test_descendants_rejects_single_operator_s0_9():
    ops = [qml.Hadamard(0)]
    cg = _make_graph(ops)
    with pytest.raises(ValueError, match='accepts an iterable'):
        cg.descendants(ops[0])

def test_ancestors_rejects_repeated_operator_s0_10():
    op = qml.Hadamard(0)
    ops = [op, op]
    cg = _make_graph(ops)
    with pytest.raises(ValueError, match='occurs multiple times'):
        cg.ancestors([op])

def test_descendants_rejects_repeated_operator_s0_11():
    op = qml.Hadamard(0)
    ops = [op, op]
    cg = _make_graph(ops)
    with pytest.raises(ValueError, match='occurs multiple times'):
        cg.descendants([op])

def test_ancestors_of_indexes_and_descendants_of_indexes_s0_12():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = _make_graph(ops)
    assert cg.ancestors_of_indexes([2], sort=True) == [ops[0], ops[1]]
    assert cg.descendants_of_indexes([0], sort=True) == [ops[1], ops[2]]

def test_nodes_between_s0_13():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = _make_graph(ops)
    between = cg.nodes_between(ops[0], ops[2])
    assert ops[0] in between
    assert ops[1] in between
    assert ops[2] in between

def test_has_path_and_has_path_idx_s0_14():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = _make_graph(ops)
    assert cg.has_path(ops[0], ops[2])
    assert not cg.has_path(ops[2], ops[0])
    assert cg.has_path(ops[0], ops[0])
    assert cg.has_path_idx(0, 2)
    assert not cg.has_path_idx(2, 0)
    assert cg.has_path_idx(1, 1)

def test_get_depth_empty_s0_15():
    cg = _make_graph([])
    assert cg.get_depth() == 0

def test_get_depth_sequential_s0_16():
    ops = [qml.Hadamard(0), qml.PauliX(0), qml.PauliY(0)]
    cg = _make_graph(ops)
    assert cg.get_depth() == 3

def test_get_depth_parallel_s0_17():
    ops = [qml.Hadamard(0), qml.Hadamard(1), qml.Hadamard(2)]
    cg = _make_graph(ops)
    assert cg.get_depth() == 1

def test_max_simultaneous_measurements_s0_18():
    ops = [qml.Hadamard(0)]
    obs = [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(0))]
    cg = _make_graph(ops, obs)
    assert cg.max_simultaneous_measurements == 2

def test_max_simultaneous_measurements_empty_s0_19():
    cg = _make_graph([])
    assert cg.max_simultaneous_measurements == 1

def test_update_node_s0_20():
    ops = [qml.Hadamard(0), qml.PauliX(0)]
    cg = _make_graph(ops)
    new_op = qml.PauliY(0)
    cg.update_node(ops[0], new_op)
    assert cg.operations[0] is new_op
    assert cg._queue[0] is new_op

def test_update_node_wire_mismatch_s0_21():
    ops = [qml.Hadamard(0)]
    cg = _make_graph(ops)
    with pytest.raises(ValueError, match='same wires'):
        cg.update_node(ops[0], qml.Hadamard(1))

def test_parametrized_layers_s0_22():
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=1), qml.CNOT([0, 1])]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[1], 'op_idx': 1}]
    cg = CircuitGraph(ops, [], Wires([0, 1]), par_info=par_info, trainable_params={0, 1})
    layers = cg.parametrized_layers
    assert len(layers) == 1
    assert layers[0].ops == [ops[0], ops[1]]
    assert layers[0].param_inds == [0, 1]
    assert layers[0].ops_inds == [0, 1]

def test_parametrized_layers_sequential_s0_23():
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[1], 'op_idx': 1}]
    cg = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params={0, 1})
    layers = cg.parametrized_layers
    assert len(layers) == 2
    assert layers[0].ops == [ops[0]]
    assert layers[1].ops == [ops[1]]

def test_iterate_parametrized_layers_s0_24():
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=1)]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[1], 'op_idx': 1}]
    cg = CircuitGraph(ops, [], Wires([0, 1]), par_info=par_info, trainable_params={0, 1})
    layer_data = list(cg.iterate_parametrized_layers())
    assert len(layer_data) == 1
    ld = layer_data[0]
    assert isinstance(ld, LayerData)
    assert ld.ops == [ops[0], ops[1]]
    assert ld.param_inds == (0, 1)

def test_layer_namedtuple_s0_25():
    layer = Layer([qml.Hadamard(0)], [0], [0])
    assert layer.ops == [qml.Hadamard(0)]
    assert layer.param_inds == [0]
    assert layer.ops_inds == [0]

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph
from pennylane.wires import Wires

def _make_graph_s1(ops, obs=None, wires=None):
    obs = obs or []
    if wires is None:
        all_wires = set()
        for o in ops + obs:
            all_wires.update(o.wires.tolist())
        wires = Wires(sorted(all_wires))
    return CircuitGraph(ops, obs, wires)

def test_serialize_with_observables_and_params_s1_1():
    """serialize must include op names, params, wires, and observable info."""
    ops = [qml.RX(0.5, wires=0), qml.CNOT(wires=[0, 1])]
    obs = [qml.expval(qml.PauliZ(1))]
    g = _make_graph_s1(ops, obs)
    s = g.serialize()
    assert s == 'RX!0.5![0]CNOT[0, 1]|||ExpectationMP!PauliZ[1]'

def test_serialize_observable_without_obs_attribute_s1_2():
    """When mp.obs is None, serialize uses 'Identity' and empty data."""
    ops = [qml.Hadamard(wires=0)]
    obs = [qml.expval(qml.PauliZ(0))]
    g = _make_graph_s1(ops, obs)
    s = g.serialize()
    assert s.endswith('|||ExpectationMP!PauliZ[0]')
    assert s.startswith('Hadamard[0]|||')

def test_serialize_observable_with_data_s1_3():
    """Observable with parameters (e.g. Hermitian) includes its data."""
    H = np.array([[1.0, 0.0], [0.0, -1.0]])
    ops = [qml.Hadamard(wires=0)]
    obs = [qml.expval(qml.Hermitian(H, wires=0))]
    g = _make_graph_s1(ops, obs)
    s = g.serialize()
    assert 'Hermitian' in s
    assert '|||' in s
    obs_part = s.split('|||', 1)[1]
    assert obs_part.startswith('ExpectationMP!')
    assert 'Hermitian' in obs_part

def test_serialize_identity_observable_s1_4():
    """An observable that is itself the measurement (obs is mp) uses Identity."""
    ops = [qml.PauliX(wires=0)]
    obs = [qml.expval(qml.Identity(0))]
    g = _make_graph_s1(ops, obs)
    s = g.serialize()
    assert s == 'PauliX[0]|||ExpectationMP!Identity[0]'

def test_serialize_no_observables_s1_5():
    ops = [qml.RY(1.25, wires=0)]
    g = _make_graph_s1(ops)
    s = g.serialize()
    assert s == 'RY!1.25![0]|||'

def test_update_node_replaces_operation_s1_6():
    ops = [qml.RX(0.5, wires=0), qml.CNOT(wires=[0, 1])]
    g = _make_graph_s1(ops)
    old = ops[0]
    new = qml.RY(0.7, wires=0)
    g.update_node(old, new)
    assert g.operations[0] is new
    assert g.operations[1] is ops[1]
    from pennylane.queuing import WrappedObj
    assert WrappedObj(new) in g._inds_for_objs
    assert WrappedObj(old) not in g._inds_for_objs

def test_update_node_replaces_observable_s1_7():
    ops = [qml.Hadamard(wires=0)]
    obs = [qml.expval(qml.PauliZ(0))]
    g = _make_graph_s1(ops, obs)
    old = obs[0]
    new = qml.expval(qml.PauliX(0))
    g.update_node(old, new)
    assert g.observables[0] is new
    assert g.operations[0] is ops[0]

def test_update_node_wire_mismatch_raises_s1_8():
    ops = [qml.RX(0.5, wires=0)]
    g = _make_graph_s1(ops)
    with pytest.raises(ValueError, match='same wires'):
        g.update_node(ops[0], qml.RY(0.5, wires=1))

def test_update_node_updates_queue_s1_9():
    ops = [qml.RX(0.5, wires=0)]
    g = _make_graph_s1(ops)
    old = ops[0]
    new = qml.RY(0.9, wires=0)
    g.update_node(old, new)
    assert new in g._queue
    assert old not in g._queue

def test_has_path_same_object_returns_true_s1_10():
    ops = [qml.RX(0.5, wires=0)]
    g = _make_graph_s1(ops)
    assert g.has_path(ops[0], ops[0]) is True

def test_has_path_connected_s1_11():
    ops = [qml.Hadamard(wires=0), qml.CNOT(wires=[0, 1]), qml.PauliX(wires=1)]
    g = _make_graph_s1(ops)
    assert g.has_path(ops[0], ops[2]) is True
    assert g.has_path(ops[1], ops[2]) is True

def test_has_path_not_connected_s1_12():
    ops = [qml.Hadamard(wires=0), qml.PauliX(wires=1)]
    g = _make_graph_s1(ops)
    assert g.has_path(ops[0], ops[1]) is False

def test_has_path_idx_works_with_repeated_s1_13():
    ops = [qml.RX(0.1, wires=0), qml.RX(0.2, wires=0)]
    g = _make_graph_s1(ops)
    assert g.has_path_idx(0, 1) is True
    assert g.has_path_idx(1, 0) is False

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph, _construct_graph_from_queue, _get_wires
from pennylane.measurements import MeasurementProcess
from pennylane.ops.op_math.condition import Conditional
from pennylane.ops.mid_measure import MidMeasure, PauliMeasure
from pennylane.queuing import WrappedObj
from pennylane.resource import ResourcesOperation
from pennylane.wires import Wires

def _make_graph_s2(ops, obs=None, wires=None):
    obs = obs or []
    if wires is None:
        all_wires = set()
        for o in ops + obs:
            all_wires.update(o.wires.tolist())
        wires = Wires(sorted(all_wires))
    return CircuitGraph(ops, obs, wires)

def test_has_path_identity_returns_true_s2_1():
    """has_path(a, a) returns True without touching the graph."""
    with qml.queuing.AnnotatedQueue() as q:
        op = qml.PauliX(0)
    graph = _make_graph_s2([op])
    assert graph.has_path(op, op) is True

def test_has_path_forward_true_s2_2():
    with qml.queuing.AnnotatedQueue() as q:
        h = qml.Hadamard(0)
        cnot = qml.CNOT([0, 1])
        x = qml.PauliX(1)
    graph = _make_graph_s2([h, cnot, x])
    assert graph.has_path(h, x) is True
    assert graph.has_path(h, cnot) is True
    assert graph.has_path(cnot, x) is True

def test_has_path_backward_false_s2_3():
    with qml.queuing.AnnotatedQueue() as q:
        h = qml.Hadamard(0)
        cnot = qml.CNOT([0, 1])
        x = qml.PauliX(1)
    graph = _make_graph_s2([h, cnot, x])
    assert graph.has_path(x, h) is False
    assert graph.has_path(cnot, h) is False

def test_has_path_disconnected_false_s2_4():
    with qml.queuing.AnnotatedQueue() as q:
        h = qml.Hadamard(0)
        x = qml.PauliX(1)
    graph = _make_graph_s2([h, x])
    assert graph.has_path(h, x) is False
    assert graph.has_path(x, h) is False

def test_construct_graph_mid_measure_node_registered_s2_5():
    """MidMeasure ops are registered in mid_measure_nodes (line 76)."""
    with qml.queuing.AnnotatedQueue() as q:
        m = qml.measure(0)
    queue = list(q.queue)
    graph, inds, nodes = _construct_graph_from_queue(queue, Wires([0]))
    assert graph.num_nodes() == len(queue)
    assert any((isinstance(k.obj, MidMeasure) for k in inds.keys()))

def test_construct_graph_conditional_adds_edge_s2_6():
    """Conditional ops add an edge from the mid-measure node (lines 82-84)."""
    with qml.queuing.AnnotatedQueue() as q:
        m = qml.measure(0)
        qml.cond(m, qml.PauliX)(1)
    queue = list(q.queue)
    graph, inds, nodes = _construct_graph_from_queue(queue, Wires([0, 1]))
    cond_idx = None
    mid_idx = None
    for i, obj in enumerate(queue):
        if isinstance(obj, Conditional):
            cond_idx = i
        if isinstance(obj, MidMeasure):
            mid_idx = i
    assert cond_idx is not None
    assert mid_idx is not None
    assert graph.has_edge(mid_idx, cond_idx)

def test_construct_graph_conditional_no_duplicate_edge_s2_7():
    """If the edge already exists (e.g. via shared wire), no duplicate is added."""
    with qml.queuing.AnnotatedQueue() as q:
        m = qml.measure(0)
        qml.cond(m, qml.PauliX)(0)
    queue = list(q.queue)
    graph, inds, nodes = _construct_graph_from_queue(queue, Wires([0]))
    cond_idx = None
    mid_idx = None
    for i, obj in enumerate(queue):
        if isinstance(obj, Conditional):
            cond_idx = i
        if isinstance(obj, MidMeasure):
            mid_idx = i
    assert graph.has_edge(mid_idx, cond_idx)
    assert len(graph.get_all_edge_data(mid_idx, cond_idx)) == 1

def test_construct_graph_pauli_measure_registered_s2_8():
    """PauliMeasure ops are also registered (line 75-76)."""
    with qml.queuing.AnnotatedQueue() as q:
        pm = qml.pauli_measure('XY', wires=[0, 1])
    queue = list(q.queue)
    graph, inds, nodes = _construct_graph_from_queue(queue, Wires([0, 1]))
    assert graph.num_nodes() == len(queue)
    assert any((isinstance(k.obj, PauliMeasure) for k in inds.keys()))

def test_depth_with_resources_operation_s2_9():
    """_depth uses resources().depth for ResourcesOperation nodes (line 438)."""
    with qml.queuing.AnnotatedQueue() as q:
        qml.QFT(wires=[0, 1])
    ops = list(q.queue)
    graph = _make_graph_s2(ops)
    depth = graph.get_depth()
    assert isinstance(depth, int)
    assert depth >= 1

def test_depth_empty_circuit_is_zero_s2_10():
    graph = CircuitGraph([], [], Wires([]))
    assert graph.get_depth() == 0

def test_depth_simple_chain_s2_11():
    with qml.queuing.AnnotatedQueue() as q:
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        qml.PauliX(1)
    graph = _make_graph_s2(list(q.queue))
    assert graph.get_depth() == 3

def test_depth_parallel_ops_s2_12():
    with qml.queuing.AnnotatedQueue() as q:
        qml.Hadamard(0)
        qml.Hadamard(1)
    graph = _make_graph_s2(list(q.queue))
    assert graph.get_depth() == 1

def test_depth_resources_operation_contributes_weight_s2_13():
    """A ResourcesOperation with depth > 1 should increase the longest path."""
    with qml.queuing.AnnotatedQueue() as q:
        qml.QFT(wires=[0, 1])
        qml.PauliX(0)
    ops = list(q.queue)
    graph = _make_graph_s2(ops)
    depth = graph.get_depth()
    assert depth >= 2

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph, _construct_graph_from_queue, _get_wires
from pennylane.measurements import MeasurementProcess
from pennylane.ops.op_math.condition import Conditional
from pennylane.ops.mid_measure import MidMeasure, PauliMeasure
from pennylane.queuing import WrappedObj
from pennylane.resource import ResourcesOperation
from pennylane.wires import Wires

def _make_graph_s3(ops, obs=None, wires=None):
    obs = obs or []
    if wires is None:
        all_wires = set()
        for o in ops + obs:
            all_wires.update(o.wires.tolist())
        wires = Wires(sorted(all_wires))
    return CircuitGraph(ops, obs, wires)

def test_has_path_identity_returns_true_s3_1():
    """has_path(a, a) returns True without touching the graph."""
    with qml.queuing.AnnotatedQueue() as q:
        op = qml.PauliX(0)
    graph = _make_graph_s3([op])
    assert graph.has_path(op, op) is True

def test_has_path_forward_true_s3_2():
    with qml.queuing.AnnotatedQueue() as q:
        h = qml.Hadamard(0)
        cnot = qml.CNOT([0, 1])
        x = qml.PauliX(1)
    graph = _make_graph_s3([h, cnot, x])
    assert graph.has_path(h, x) is True
    assert graph.has_path(h, cnot) is True
    assert graph.has_path(cnot, x) is True

def test_has_path_backward_false_s3_3():
    with qml.queuing.AnnotatedQueue() as q:
        h = qml.Hadamard(0)
        cnot = qml.CNOT([0, 1])
        x = qml.PauliX(1)
    graph = _make_graph_s3([h, cnot, x])
    assert graph.has_path(x, h) is False
    assert graph.has_path(cnot, h) is False

def test_has_path_disconnected_false_s3_4():
    with qml.queuing.AnnotatedQueue() as q:
        h = qml.Hadamard(0)
        x = qml.PauliX(1)
    graph = _make_graph_s3([h, x])
    assert graph.has_path(h, x) is False
    assert graph.has_path(x, h) is False

def test_has_path_repeated_op_raises_s3_5():
    """Repeated operations trigger the ValueError branch (line 485).

    We construct the graph manually so that the same WrappedObj key maps to
    multiple indices, which is what the check inspects.
    """
    with qml.queuing.AnnotatedQueue() as q:
        x1 = qml.PauliX(0)
        x2 = qml.PauliX(0)
    graph = _make_graph_s3([x1, x2])
    key = WrappedObj(x1)
    graph._inds_for_objs[key] = [0, 1]
    with pytest.raises(ValueError, match='has_path does not work with operations that have been repeated'):
        graph.has_path(x1, x2)

def test_has_path_repeated_second_arg_raises_s3_6():
    with qml.queuing.AnnotatedQueue() as q:
        h = qml.Hadamard(0)
        x1 = qml.PauliX(0)
        x2 = qml.PauliX(0)
    graph = _make_graph_s3([h, x1, x2])
    key = WrappedObj(x1)
    graph._inds_for_objs[key] = [1, 2]
    with pytest.raises(ValueError, match='has_path does not work with operations that have been repeated'):
        graph.has_path(h, x1)

def test_construct_graph_mid_measure_node_registered_s3_7():
    """MidMeasure ops are registered in mid_measure_nodes (line 76)."""
    with qml.queuing.AnnotatedQueue() as q:
        m = qml.measure(0)
    queue = list(q.queue)
    graph, inds, nodes = _construct_graph_from_queue(queue, Wires([0]))
    assert graph.num_nodes() == len(queue)
    assert any((isinstance(k.obj, MidMeasure) for k in inds.keys()))

def test_construct_graph_conditional_adds_edge_s3_8():
    """Conditional ops add an edge from the mid-measure node (lines 82-84)."""
    with qml.queuing.AnnotatedQueue() as q:
        m = qml.measure(0)
        qml.cond(m, qml.PauliX)(1)
    queue = list(q.queue)
    graph, inds, nodes = _construct_graph_from_queue(queue, Wires([0, 1]))
    cond_idx = None
    mid_idx = None
    for i, obj in enumerate(queue):
        if isinstance(obj, Conditional):
            cond_idx = i
        if isinstance(obj, MidMeasure):
            mid_idx = i
    assert cond_idx is not None
    assert mid_idx is not None
    assert graph.has_edge(mid_idx, cond_idx)

def test_construct_graph_conditional_no_duplicate_edge_s3_9():
    """If the edge already exists (e.g. via shared wire), no duplicate is added."""
    with qml.queuing.AnnotatedQueue() as q:
        m = qml.measure(0)
        qml.cond(m, qml.PauliX)(0)
    queue = list(q.queue)
    graph, inds, nodes = _construct_graph_from_queue(queue, Wires([0]))
    cond_idx = None
    mid_idx = None
    for i, obj in enumerate(queue):
        if isinstance(obj, Conditional):
            cond_idx = i
        if isinstance(obj, MidMeasure):
            mid_idx = i
    assert graph.has_edge(mid_idx, cond_idx)
    assert len(graph.get_all_edge_data(mid_idx, cond_idx)) == 1

def test_construct_graph_pauli_measure_registered_s3_10():
    """PauliMeasure ops are also registered (line 75-76)."""
    with qml.queuing.AnnotatedQueue() as q:
        pm = qml.pauli_measure('XY', wires=[0, 1])
    queue = list(q.queue)
    graph, inds, nodes = _construct_graph_from_queue(queue, Wires([0, 1]))
    assert graph.num_nodes() == len(queue)
    assert any((isinstance(k.obj, PauliMeasure) for k in inds.keys()))

def test_depth_with_resources_operation_s3_11():
    """_depth uses resources().depth for ResourcesOperation nodes (line 438)."""
    with qml.queuing.AnnotatedQueue() as q:
        qml.QFT(wires=[0, 1])
    ops = list(q.queue)
    graph = _make_graph_s3(ops)
    depth = graph.get_depth()
    assert isinstance(depth, int)
    assert depth >= 1

def test_depth_empty_circuit_is_zero_s3_12():
    graph = CircuitGraph([], [], Wires([]))
    assert graph.get_depth() == 0

def test_depth_simple_chain_s3_13():
    with qml.queuing.AnnotatedQueue() as q:
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        qml.PauliX(1)
    graph = _make_graph_s3(list(q.queue))
    assert graph.get_depth() == 3

def test_depth_parallel_ops_s3_14():
    with qml.queuing.AnnotatedQueue() as q:
        qml.Hadamard(0)
        qml.Hadamard(1)
    graph = _make_graph_s3(list(q.queue))
    assert graph.get_depth() == 1

def test_depth_resources_operation_contributes_weight_s3_15():
    """A ResourcesOperation with depth > 1 should increase the longest path."""
    with qml.queuing.AnnotatedQueue() as q:
        qml.QFT(wires=[0, 1])
        qml.PauliX(0)
    ops = list(q.queue)
    graph = _make_graph_s3(ops)
    depth = graph.get_depth()
    assert depth >= 2

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph, Layer, LayerData, _construct_graph_from_queue, _get_wires
from pennylane.wires import Wires

def _make_graph_s4(ops, obs=None, wires=None):
    obs = obs or []
    if wires is None:
        all_w = set()
        for o in ops + obs:
            all_w.update(o.wires.tolist())
        wires = Wires(sorted(all_w))
    return CircuitGraph(ops, obs, wires)

def test_fceg_r1_serialize_roundtrip_and_hash_s4_1():
    ops = [qml.RX(0.37, wires=0), qml.CNOT(wires=[0, 1])]
    obs = [qml.expval(qml.PauliZ(1))]
    cg = _make_graph_s4(ops, obs, Wires([0, 1]))
    s = cg.serialize()
    assert s == 'RX!0.37![0]CNOT[0, 1]|||ExpectationMP!PauliZ[1]'
    assert cg.hash == hash(s)

def test_fceg_r1_wire_indices_and_ancestors_descendants_s4_2():
    ops = [qml.Hadamard(wires=0), qml.CNOT(wires=[0, 1]), qml.PauliX(wires=1), qml.PauliY(wires=0)]
    cg = _make_graph_s4(ops, [], Wires([0, 1]))
    assert cg.wire_indices(0) == [0, 1, 3]
    assert cg.wire_indices(1) == [1, 2]
    anc = cg.ancestors([ops[2]])
    anc_ids = {id(o) for o in anc}
    assert id(ops[0]) in anc_ids
    assert id(ops[1]) in anc_ids
    assert id(ops[2]) not in anc_ids
    desc = cg.descendants([ops[0]])
    desc_ids = {id(o) for o in desc}
    assert id(ops[1]) in desc_ids
    assert id(ops[2]) in desc_ids
    assert id(ops[3]) in desc_ids
    assert id(ops[0]) not in desc_ids
    anc_idx = cg.ancestors_of_indexes([2], sort=True)
    assert [id(o) for o in anc_idx] == [id(ops[0]), id(ops[1])]
    desc_idx = cg.descendants_of_indexes([0], sort=True)
    assert [id(o) for o in desc_idx] == [id(ops[1]), id(ops[2]), id(ops[3])]

def test_fceg_r1_nodes_between_and_has_path_s4_3():
    ops = [qml.Hadamard(wires=0), qml.CNOT(wires=[0, 1]), qml.PauliX(wires=1)]
    cg = _make_graph_s4(ops, [], Wires([0, 1]))
    between = cg.nodes_between(ops[0], ops[2])
    between_ids = {id(o) for o in between}
    assert id(ops[0]) in between_ids
    assert id(ops[1]) in between_ids
    assert id(ops[2]) in between_ids
    assert cg.has_path(ops[0], ops[2]) is True
    assert cg.has_path(ops[2], ops[0]) is False
    assert cg.has_path(ops[0], ops[0]) is True
    assert cg.has_path_idx(0, 2) is True
    assert cg.has_path_idx(2, 0) is False
    assert cg.has_path_idx(1, 1) is True

def test_fceg_r1_depth_and_max_simultaneous_measurements_s4_4():
    ops = [qml.RX(0.37, wires=0), qml.RY(0.73, wires=1), qml.CNOT(wires=[0, 1]), qml.RZ(0.11, wires=0)]
    obs = [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(0))]
    cg = _make_graph_s4(ops, obs, Wires([0, 1]))
    assert cg.get_depth() == 3
    assert cg.max_simultaneous_measurements == 2
    cg2 = _make_graph_s4(ops, [], Wires([0, 1]))
    assert cg2.max_simultaneous_measurements == 1

def test_fceg_r1_update_node_and_parametrized_layers_s4_5():
    ops = [qml.RX(0.37, wires=0), qml.CNOT(wires=[0, 1]), qml.RY(0.73, wires=1)]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[2], 'op_idx': 2}]
    cg = CircuitGraph(ops, [], Wires([0, 1]), par_info=par_info, trainable_params={0, 1})
    layers = cg.parametrized_layers
    assert len(layers) == 2
    assert layers[0].ops == [ops[0]]
    assert layers[0].param_inds == [0]
    assert layers[0].ops_inds == [0]
    assert layers[1].ops == [ops[2]]
    assert layers[1].param_inds == [1]
    assert layers[1].ops_inds == [2]
    layer_data = list(cg.iterate_parametrized_layers())
    assert len(layer_data) == 2
    ld0 = layer_data[0]
    assert isinstance(ld0, LayerData)
    assert ld0.ops == [ops[0]]
    assert ld0.param_inds == (0,)
    assert ld0.pre_ops == []
    post_ids = {id(o) for o in ld0.post_ops}
    assert id(ops[1]) in post_ids
    assert id(ops[2]) in post_ids
    new_op = qml.RY(0.5, wires=0)
    cg.update_node(ops[0], new_op)
    assert cg.operations[0] is new_op
    with pytest.raises(ValueError, match='same wires'):
        cg.update_node(new_op, qml.RY(0.5, wires=1))

def test_fceg_r1_conditional_and_midmeasure_edges_s4_6():
    with qml.queuing.AnnotatedQueue() as q:
        m = qml.measure(0)
        qml.cond(m, qml.PauliX)(1)
    ops = list(q.queue)
    cg = _make_graph_s4(ops, [], Wires([0, 1]))
    graph = cg.graph
    assert graph.num_nodes() == 2
    edges = set(graph.edge_list())
    assert (0, 1) in edges

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph, Layer, LayerData, _construct_graph_from_queue, _get_wires
from pennylane.wires import Wires

def _make_graph_s5(ops, obs=None, wires=None):
    obs = obs or []
    if wires is None:
        all_w = set()
        for o in ops + obs:
            all_w.update(o.wires.tolist())
        wires = Wires(sorted(all_w))
    return CircuitGraph(ops, obs, wires)

def test_fceg_r1_get_wires_identity_uses_all_wires_s5_1():
    op = qml.Identity()
    all_wires = Wires([0, 1, 2])
    res = _get_wires(op, all_wires)
    assert res == all_wires
    op2 = qml.PauliX(1)
    res2 = _get_wires(op2, all_wires)
    assert res2 == Wires([1])

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph, Layer, LayerData, _construct_graph_from_queue, _get_wires
from pennylane.wires import Wires

def _make_graph_s6(ops, obs=None, wires=None):
    obs = obs or []
    if wires is None:
        all_w = set()
        for o in ops + obs:
            all_w.update(o.wires.tolist())
        wires = Wires(sorted(all_w))
    return CircuitGraph(ops, obs, wires)

def test_fceg_r2_get_wires_identity_returns_all_wires_s6_1():
    all_wires = Wires([0, 1, 2])
    op = qml.Identity(0)
    op_nowire = qml.I()
    assert len(op_nowire.wires) == 0
    res = _get_wires(op_nowire, all_wires)
    assert res is all_wires
    res2 = _get_wires(op, all_wires)
    assert res2 == Wires([0])

def test_fceg_r2_construct_graph_from_queue_edges_and_inds_s6_2():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    all_wires = Wires([0, 1])
    graph, inds_for_objs, nodes_on_wires = _construct_graph_from_queue(ops, all_wires)
    assert graph.num_nodes() == 3
    edges = set(graph.edge_list())
    assert (0, 1) in edges
    assert (1, 2) in edges
    assert (0, 2) not in edges
    assert nodes_on_wires[0] == [0, 1]
    assert nodes_on_wires[1] == [1, 2]

def test_fceg_r2_serialize_exact_string_s6_3():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.RX(0.5, wires=0), qml.CNOT([0, 1])]
        obs = [qml.expval(qml.PauliZ(1))]
    cg = _make_graph_s6(ops, obs, Wires([0, 1]))
    s = cg.serialize()
    assert s == 'RX!0.5![0]CNOT[0, 1]|||ExpectationMP!PauliZ[1]'
    assert cg.hash == hash(s)

def test_fceg_r2_ancestors_descendants_roundtrip_s6_4():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1), qml.PauliY(0)]
    cg = _make_graph_s6(ops, wires=Wires([0, 1]))
    anc_idx = cg.ancestors_of_indexes([2], sort=True)
    anc_ops = cg.ancestors([ops[2]], sort=True)
    assert [id(o) for o in anc_idx] == [id(o) for o in anc_ops]
    desc_idx = cg.descendants_of_indexes([0], sort=True)
    desc_ops = cg.descendants([ops[0]], sort=True)
    assert [id(o) for o in desc_idx] == [id(o) for o in desc_ops]

def test_fceg_r2_ancestors_rejects_single_operator_s6_5():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = _make_graph_s6(ops, wires=Wires([0, 1]))
    with pytest.raises(ValueError, match='accepts an iterable'):
        cg.ancestors(ops[0])
    with pytest.raises(ValueError, match='accepts an iterable'):
        cg.descendants(ops[0])

def test_fceg_r2_has_path_and_idx_consistency_s6_6():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = _make_graph_s6(ops, wires=Wires([0, 1]))
    assert cg.has_path(ops[0], ops[2]) is True
    assert cg.has_path_idx(0, 2) is True
    assert cg.has_path(ops[2], ops[0]) is False
    assert cg.has_path_idx(2, 0) is False
    assert cg.has_path(ops[0], ops[0]) is True
    assert cg.has_path_idx(1, 1) is True

def test_fceg_r2_nodes_between_exact_s6_7():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = _make_graph_s6(ops, wires=Wires([0, 1]))
    between = cg.nodes_between(ops[0], ops[2])
    ids = [id(o) for o in between]
    assert id(ops[0]) in ids
    assert id(ops[1]) in ids
    assert id(ops[2]) in ids

def test_fceg_r2_update_node_wire_mismatch_raises_s6_8():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = _make_graph_s6(ops, wires=Wires([0, 1]))
    with qml.queuing.QueuingManager.stop_recording():
        new_op = qml.PauliX(1)
    with pytest.raises(ValueError, match='same wires'):
        cg.update_node(ops[0], new_op)
    with qml.queuing.QueuingManager.stop_recording():
        new_op2 = qml.PauliZ(0)
    cg.update_node(ops[0], new_op2)
    assert cg.operations[0] is new_op2
    assert cg._queue[0] is new_op2

def test_fceg_r2_depth_and_max_simultaneous_measurements_s6_9():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
        obs = [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(0))]
    cg = _make_graph_s6(ops, obs, Wires([0, 1]))
    assert cg.get_depth() == 3
    assert cg.max_simultaneous_measurements == 2
    cg2 = _make_graph_s6(ops, [], Wires([0, 1]))
    assert cg2.max_simultaneous_measurements == 1

# === Segment 7 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph, Layer, LayerData, _construct_graph_from_queue, _get_wires
from pennylane.wires import Wires

def _make_graph_s7(ops, obs=None, wires=None):
    obs = obs or []
    if wires is None:
        all_w = set()
        for o in ops + obs:
            all_w.update(o.wires.tolist())
        wires = Wires(sorted(all_w))
    return CircuitGraph(ops, obs, wires)

def test_fceg_r2_ancestors_rejects_repeated_operator_s7_1():
    with qml.queuing.QueuingManager.stop_recording():
        h = qml.Hadamard(0)
        cnot = qml.CNOT([0, 1])
    ops = [h, h, cnot]
    cg = _make_graph_s7(ops, wires=Wires([0, 1]))
    with pytest.raises(ValueError, match='occurs multiple times'):
        cg.ancestors([h])
    with pytest.raises(ValueError, match='occurs multiple times'):
        cg.descendants([h])
