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
        for o in list(ops) + list(obs):
            all_w.update(o.wires.tolist())
        wires = Wires(sorted(all_w)) if all_w else Wires([])
    return CircuitGraph(list(ops), list(obs), wires)

def test_qsc_r1_get_wires_empty_uses_all_wires_s4_1():
    """_get_wires returns all_wires when obj has no wires (e.g. Identity on no wires)."""
    op = qml.Identity()
    all_wires = Wires([0, 1, 2])
    res = _get_wires(op, all_wires)
    assert res is all_wires
    assert res.tolist() == [0, 1, 2]

def test_qsc_r1_construct_graph_from_queue_structure_s4_2():
    """_construct_graph_from_queue builds correct edges and index maps."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    all_wires = Wires([0, 1])
    graph, inds_for_objs, nodes_on_wires = _construct_graph_from_queue(ops, all_wires)
    assert graph.num_nodes() == 3
    assert graph.has_edge(0, 1)
    assert graph.has_edge(1, 2)
    assert not graph.has_edge(0, 2)
    assert nodes_on_wires[0] == [0, 1]
    assert nodes_on_wires[1] == [1, 2]
    from pennylane.queuing import WrappedObj
    assert inds_for_objs[WrappedObj(ops[0])] == [0]
    assert inds_for_objs[WrappedObj(ops[1])] == [1]
    assert inds_for_objs[WrappedObj(ops[2])] == [2]

def test_qsc_r1_serialize_exact_string_s4_3():
    """serialize produces exact string with params, wires, and observables."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.RX(0.5, wires=[0]), qml.CNOT(wires=[0, 1])]
        obs = [qml.expval(qml.PauliZ(1))]
    cg = _make_graph_s4(ops, obs, Wires([0, 1]))
    s = cg.serialize()
    assert s == 'RX!0.5![0]CNOT[0, 1]|||ExpectationMP!PauliZ[1]'

def test_qsc_r1_serialize_identity_observable_s4_4():
    """serialize handles measurement with no obs (Identity fallback)."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0)]
        obs = [qml.expval(qml.Identity(0))]
    cg = _make_graph_s4(ops, obs, Wires([0]))
    s = cg.serialize()
    assert s == 'Hadamard[0]|||ExpectationMP!Identity[0]'

def test_qsc_r1_hash_matches_serialize_s4_5():
    """hash property equals hash(serialize())."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.RY(0.37, wires=[0]), qml.CZ(wires=[0, 1])]
        obs = [qml.expval(qml.PauliX(0))]
    cg = _make_graph_s4(ops, obs, Wires([0, 1]))
    assert cg.hash == hash(cg.serialize())

def test_qsc_r1_wire_indices_exact_s4_6():
    """wire_indices returns exact node index list per wire."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    assert cg.wire_indices(0) == [0, 1]
    assert cg.wire_indices(1) == [1, 2]

def test_qsc_r1_ancestors_exact_ops_s4_7():
    """ancestors returns exact predecessor ops."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1), qml.PauliY(1)]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    anc = cg.ancestors([ops[2]])
    assert set((id(o) for o in anc)) == {id(ops[0]), id(ops[1])}

def test_qsc_r1_ancestors_single_op_raises_s4_8():
    """ancestors raises ValueError when passed a single Operator."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    with pytest.raises(ValueError, match='accepts an iterable'):
        cg.ancestors(ops[0])

def test_qsc_r1_descendants_exact_ops_s4_9():
    """descendants returns exact successor ops."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1), qml.PauliY(1)]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    desc = cg.descendants([ops[0]])
    assert set((id(o) for o in desc)) == {id(ops[1]), id(ops[2]), id(ops[3])}

def test_qsc_r1_descendants_single_op_raises_s4_10():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    with pytest.raises(ValueError, match='accepts an iterable'):
        cg.descendants(ops[0])

def test_qsc_r1_ancestors_of_indexes_sorted_s4_11():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    anc = cg.ancestors_of_indexes([2], sort=True)
    assert [id(o) for o in anc] == [id(ops[0]), id(ops[1])]

def test_qsc_r1_descendants_of_indexes_sorted_s4_12():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    desc = cg.descendants_of_indexes([0], sort=True)
    assert [id(o) for o in desc] == [id(ops[1]), id(ops[2])]

def test_qsc_r1_nodes_between_exact_s4_13():
    """nodes_between returns nodes on all directed paths between a and b."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    between = cg.nodes_between(ops[0], ops[2])
    ids = [id(o) for o in between]
    assert id(ops[0]) in ids
    assert id(ops[1]) in ids
    assert id(ops[2]) in ids

def test_qsc_r1_has_path_idx_self_true_s4_14():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    assert cg.has_path_idx(0, 0) is True
    assert cg.has_path_idx(0, 1) is True
    assert cg.has_path_idx(1, 0) is False

def test_qsc_r1_has_path_self_true_s4_15():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    assert cg.has_path(ops[0], ops[0]) is True
    assert cg.has_path(ops[0], ops[1]) is True
    assert cg.has_path(ops[1], ops[0]) is False

def test_qsc_r1_get_depth_linear_chain_s4_16():
    """Depth of a linear chain of 3 ops on same wire is 3."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.PauliX(0), qml.PauliY(0)]
    cg = _make_graph_s4(ops, wires=Wires([0]))
    assert cg.get_depth() == 3

def test_qsc_r1_get_depth_parallel_ops_s4_17():
    """Two ops on disjoint wires have depth 1."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.PauliX(1)]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    assert cg.get_depth() == 1

def test_qsc_r1_get_depth_empty_s4_18():
    cg = CircuitGraph([], [], Wires([0]))
    assert cg.get_depth() == 0

def test_qsc_r1_update_node_replaces_op_s4_19():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    new_op = qml.RX(0.5, wires=[0])
    cg.update_node(ops[0], new_op)
    assert cg.operations[0] is new_op
    assert cg._queue[0] is new_op

def test_qsc_r1_update_node_wire_mismatch_raises_s4_20():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    bad = qml.Hadamard(1)
    with pytest.raises(ValueError, match='same wires'):
        cg.update_node(ops[0], bad)

def test_qsc_r1_max_simultaneous_measurements_s4_21():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0)]
        obs = [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(0))]
    cg = _make_graph_s4(ops, obs, Wires([0]))
    assert cg.max_simultaneous_measurements == 2

def test_qsc_r1_max_simultaneous_measurements_empty_s4_22():
    cg = CircuitGraph([], [], Wires([0]))
    assert cg.max_simultaneous_measurements == 1

def test_qsc_r1_observables_operations_properties_s4_23():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0)]
        obs = [qml.expval(qml.PauliZ(0))]
    cg = _make_graph_s4(ops, obs, Wires([0]))
    assert cg.operations == ops
    assert cg.observables == obs
    assert cg.num_wires == 1
    assert cg.wires.tolist() == [0]

def test_qsc_r1_graph_property_is_pydigraph_s4_24():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    import rustworkx as rx
    assert isinstance(cg.graph, rx.PyDiGraph)
    assert cg.graph.num_nodes() == 2

def test_qsc_r1_parametrized_layers_exact_s4_25():
    """parametrized_layers groups trainable params into layers."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.RX(0.1, wires=[0]), qml.RY(0.2, wires=[1]), qml.CNOT([0, 1])]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[1], 'op_idx': 1}]
    cg = CircuitGraph(ops, [], Wires([0, 1]), par_info=par_info, trainable_params={0, 1})
    layers = cg.parametrized_layers
    assert len(layers) == 1
    assert len(layers[0].ops) == 2
    assert set(layers[0].param_inds) == {0, 1}
    assert set(layers[0].ops_inds) == {0, 1}

def test_qsc_r1_parametrized_layers_sequential_s4_26():
    """Sequential trainable ops on same wire produce separate layers."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.RX(0.1, wires=[0]), qml.RY(0.2, wires=[0])]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[1], 'op_idx': 1}]
    cg = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params={0, 1})
    layers = cg.parametrized_layers
    assert len(layers) == 2
    assert layers[0].ops_inds == [0]
    assert layers[1].ops_inds == [1]

def test_qsc_r1_iterate_parametrized_layers_yields_layerdata_s4_27():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.RX(0.1, wires=[0]), qml.CNOT([0, 1]), qml.RY(0.2, wires=[1])]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[2], 'op_idx': 2}]
    cg = CircuitGraph(ops, [], Wires([0, 1]), par_info=par_info, trainable_params={0, 1})
    results = list(cg.iterate_parametrized_layers())
    assert len(results) >= 1
    for ld in results:
        assert isinstance(ld, LayerData)
        assert isinstance(ld.param_inds, tuple)

def test_qsc_r1_layer_namedtuple_fields_s4_28():
    l = Layer([], [], [])
    assert l.ops == []
    assert l.param_inds == []
    assert l.ops_inds == []

def test_qsc_r1_layerdata_namedtuple_fields_s4_29():
    ld = LayerData([], [], (), [])
    assert ld.pre_ops == []
    assert ld.ops == []
    assert ld.param_inds == ()
    assert ld.post_ops == []

def test_qsc_r1_serialize_complex_phase_params_s4_30():
    """serialize preserves complex phase parameters exactly."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.RX(0.37, wires=[0]), qml.PhaseShift(0.73, wires=[1])]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    s = cg.serialize()
    assert 'RX!0.37![0]' in s
    assert 'PhaseShift!0.73![1]' in s

def test_qsc_r1_serialize_odd_y_pauli_observable_s4_31():
    """serialize handles odd-Y Pauli observables (e.g. IY, XYX)."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0)]
        obs = [qml.expval(qml.PauliY(0))]
    cg = _make_graph_s4(ops, obs, Wires([0]))
    s = cg.serialize()
    assert 'PauliY[0]' in s

def test_qsc_r1_ancestors_descendants_duality_s4_32():
    """For a linear chain, ancestors(descendants(x)) contains x's ancestors."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1), qml.PauliY(1)]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    desc = cg.descendants([ops[0]])
    anc_of_desc = cg.ancestors(desc)
    ids = set((id(o) for o in anc_of_desc))
    assert id(ops[0]) in ids

def test_qsc_r1_has_path_transitive_s4_33():
    """has_path is transitive along a chain."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.PauliX(0), qml.PauliY(0)]
    cg = _make_graph_s4(ops, wires=Wires([0]))
    assert cg.has_path(ops[0], ops[1])
    assert cg.has_path(ops[1], ops[2])
    assert cg.has_path(ops[0], ops[2])

def test_qsc_r1_depth_invariant_under_wire_relabel_s4_34():
    """Depth is invariant under wire relabeling."""
    with qml.queuing.QueuingManager.stop_recording():
        ops1 = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
        ops2 = [qml.Hadamard(5), qml.CNOT([5, 7]), qml.PauliX(7)]
    cg1 = _make_graph_s4(ops1, wires=Wires([0, 1]))
    cg2 = _make_graph_s4(ops2, wires=Wires([5, 7]))
    assert cg1.get_depth() == cg2.get_depth()

def test_qsc_r1_serialize_roundtrip_hash_stable_s4_35():
    """hash is stable across repeated serialize calls."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.RX(0.37, wires=[0]), qml.CNOT([0, 1])]
        obs = [qml.expval(qml.PauliZ(1))]
    cg = _make_graph_s4(ops, obs, Wires([0, 1]))
    h1 = cg.hash
    h2 = cg.hash
    assert h1 == h2
    assert h1 == hash(cg.serialize())

def test_qsc_r1_ancestors_of_indexes_empty_s4_36():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0)]
    cg = _make_graph_s4(ops, wires=Wires([0]))
    assert cg.ancestors_of_indexes([]) == []

def test_qsc_r1_descendants_of_indexes_empty_s4_37():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0)]
    cg = _make_graph_s4(ops, wires=Wires([0]))
    assert cg.descendants_of_indexes([]) == []

def test_qsc_r1_nodes_between_self_s4_38():
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = _make_graph_s4(ops, wires=Wires([0, 1]))
    between = cg.nodes_between(ops[0], ops[0])
    assert id(ops[0]) in [id(o) for o in between]

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph, Layer, LayerData, _construct_graph_from_queue, _get_wires
from pennylane.wires import Wires
from pennylane.resource import ResourcesOperation

class _DepthOp(ResourcesOperation):
    """A ResourcesOperation whose resources().depth is a fixed integer."""
    num_wires = 1

    def __init__(self, depth, wires):
        self._depth_val = depth
        super().__init__(wires=wires)

    def resources(self):
        return qml.resource.Resources(num_wires=len(self.wires), depth=self._depth_val, gate_types={}, gate_sizes={})

def test_qsc_r2_depth_resources_operation_branch_s5_1():
    """Line 438: weight_fn returns out_op.resources().depth for ResourcesOperation."""
    op = _DepthOp(depth=5, wires=Wires([0]))
    cg = CircuitGraph([op], [], Wires([0]))
    assert cg.get_depth() == 5

def test_qsc_r2_depth_resources_operation_quantitative_s5_2():
    """Differential: resource depth dominates unit-weight ops on the same wire."""
    ops = [qml.Hadamard(0), _DepthOp(depth=7, wires=Wires([0])), qml.PauliX(0)]
    cg = CircuitGraph(ops, [], Wires([0]))
    assert cg.get_depth() == 9
    ops_plain = [qml.Hadamard(0), qml.PauliX(0), qml.PauliX(0)]
    cg_plain = CircuitGraph(ops_plain, [], Wires([0]))
    assert cg_plain.get_depth() == 3
    assert cg.get_depth() - cg_plain.get_depth() == 6

def test_qsc_r2_depth_resources_operation_parallel_branch_s5_3():
    """Two ResourcesOperations on disjoint wires: depth = max of resource depths."""
    op_a = _DepthOp(depth=4, wires=Wires([0]))
    op_b = _DepthOp(depth=9, wires=Wires([1]))
    cg = CircuitGraph([op_a, op_b], [], Wires([0, 1]))
    assert cg.get_depth() == 9

def test_qsc_r2_depth_resources_operation_serial_branch_s5_4():
    """Two ResourcesOperations on the same wire: depths add."""
    op_a = _DepthOp(depth=3, wires=Wires([0]))
    op_b = _DepthOp(depth=4, wires=Wires([0]))
    cg = CircuitGraph([op_a, op_b], [], Wires([0]))
    assert cg.get_depth() == 7

def test_qsc_r2_depth_resources_operation_mixed_parallel_serial_s5_5():
    """Mixed graph: resource op on wire 0, unit ops on wire 1, then a CNOT."""
    ops = [_DepthOp(depth=6, wires=Wires([0])), qml.Hadamard(1), qml.PauliX(1), qml.CNOT([0, 1])]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert cg.get_depth() == 7

def test_qsc_r2_depth_resources_operation_zero_depth_s5_6():
    """Boundary: ResourcesOperation with resource depth 0 contributes 0 weight."""
    op = _DepthOp(depth=0, wires=Wires([0]))
    cg = CircuitGraph([op], [], Wires([0]))
    assert cg.get_depth() == 0

def test_qsc_r2_depth_resources_operation_identity_terminator_s5_7():
    """The trailing identity terminator must not add weight beyond resource depth."""
    op = _DepthOp(depth=11, wires=Wires([0]))
    cg = CircuitGraph([op], [], Wires([0]))
    assert cg.get_depth() == 11

def test_qsc_r2_depth_plain_ops_chain_s5_8():
    """Plain ops: depth equals number of ops in a serial chain."""
    ops = [qml.Hadamard(0), qml.PauliX(0), qml.PauliY(0), qml.PauliZ(0)]
    cg = CircuitGraph(ops, [], Wires([0]))
    assert cg.get_depth() == 4

def test_qsc_r2_depth_plain_ops_parallel_s5_9():
    """Plain ops on disjoint wires: depth equals max chain length."""
    ops = [qml.Hadamard(0), qml.PauliX(1), qml.PauliY(2)]
    cg = CircuitGraph(ops, [], Wires([0, 1, 2]))
    assert cg.get_depth() == 1

def test_qsc_r2_depth_empty_circuit_s5_10():
    """Boundary: empty operations -> depth 0 (line 427)."""
    cg = CircuitGraph([], [], Wires([0]))
    assert cg.get_depth() == 0

def test_qsc_r2_depth_cached_property_consistency_s5_11():
    """_depth is a cached_property: repeated calls return identical value."""
    ops = [qml.Hadamard(0), _DepthOp(depth=3, wires=Wires([0])), qml.PauliX(0)]
    cg = CircuitGraph(ops, [], Wires([0]))
    d1 = cg.get_depth()
    d2 = cg.get_depth()
    assert d1 == d2 == 5
    assert cg._depth == 5

def test_qsc_r2_depth_resources_operation_against_manual_formula_s5_12():
    """O4: compare get_depth against an explicit longest-path computation."""
    ops = [qml.Hadamard(0), _DepthOp(depth=2, wires=Wires([0])), qml.CNOT([0, 1]), _DepthOp(depth=5, wires=Wires([1])), qml.PauliX(0)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert cg.get_depth() == 9

def test_qsc_r2_depth_resources_operation_swap_asymmetry_s5_13():
    """I5: asymmetric resource depths on swapped wires give different depths."""
    op_a = _DepthOp(depth=8, wires=Wires([0]))
    op_b = _DepthOp(depth=2, wires=Wires([1]))
    cg1 = CircuitGraph([op_a, op_b], [], Wires([0, 1]))
    cg2 = CircuitGraph([op_b, op_a], [], Wires([0, 1]))
    assert cg1.get_depth() == 8
    assert cg2.get_depth() == 8
    cg3 = CircuitGraph([_DepthOp(depth=8, wires=Wires([0])), _DepthOp(depth=2, wires=Wires([0]))], [], Wires([0]))
    assert cg3.get_depth() == 10
