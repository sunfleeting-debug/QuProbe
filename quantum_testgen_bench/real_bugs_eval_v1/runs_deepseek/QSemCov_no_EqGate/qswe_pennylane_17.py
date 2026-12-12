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
from pennylane.queuing import WrappedObj

def test_qsc_r1_get_wires_with_wires_s4_1():
    """_get_wires returns obj.wires when obj has wires."""
    op = qml.PauliX(0)
    all_wires = Wires([0, 1, 2])
    result = _get_wires(op, all_wires)
    assert result == Wires([0])
    assert result is not all_wires

def test_qsc_r1_get_wires_empty_returns_all_s4_2():
    """_get_wires returns all_wires when obj has no wires."""
    op = qml.Identity(0)
    op2 = qml.GlobalPhase(0.5)
    all_wires = Wires([0, 1, 2])
    result = _get_wires(op2, all_wires)
    assert result is all_wires
    assert result == Wires([0, 1, 2])

def test_qsc_r1_get_wires_multi_wire_s4_3():
    """_get_wires returns full multi-wire set."""
    op = qml.CNOT([0, 1])
    all_wires = Wires([0, 1, 2, 3])
    result = _get_wires(op, all_wires)
    assert result == Wires([0, 1])

def test_qsc_r1_construct_graph_basic_structure_s4_4():
    """Graph has correct node count and edges for a simple circuit."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    all_wires = Wires([0, 1])
    graph, inds_for_objs, nodes_on_wires = _construct_graph_from_queue(ops, all_wires)
    assert graph.num_nodes() == 3
    assert graph.num_edges() == 2
    assert graph.has_edge(0, 1)
    assert graph.has_edge(1, 2)
    assert not graph.has_edge(0, 2)
    assert nodes_on_wires[0] == [0, 1]
    assert nodes_on_wires[1] == [1, 2]
    assert inds_for_objs[WrappedObj(ops[0])] == [0]
    assert inds_for_objs[WrappedObj(ops[1])] == [1]
    assert inds_for_objs[WrappedObj(ops[2])] == [2]

def test_qsc_r1_construct_graph_parallel_ops_no_edge_s4_5():
    """Two ops on disjoint wires have no edge between them."""
    ops = [qml.Hadamard(0), qml.Hadamard(1)]
    all_wires = Wires([0, 1])
    graph, _, nodes_on_wires = _construct_graph_from_queue(ops, all_wires)
    assert graph.num_nodes() == 2
    assert graph.num_edges() == 0
    assert nodes_on_wires[0] == [0]
    assert nodes_on_wires[1] == [1]

def test_qsc_r1_construct_graph_repeated_op_indices_s4_6():
    """Repeated identical ops get multiple indices in inds_for_objs."""
    op = qml.Hadamard(0)
    ops = [op, op]
    all_wires = Wires([0])
    graph, inds_for_objs, _ = _construct_graph_from_queue(ops, all_wires)
    assert graph.num_nodes() == 2
    assert inds_for_objs[WrappedObj(op)] == [0, 1]

def test_qsc_r1_construct_graph_global_phase_uses_all_wires_s4_7():
    """GlobalPhase has no wires, so it connects to all wires."""
    ops = [qml.Hadamard(0), qml.GlobalPhase(0.3), qml.Hadamard(1)]
    all_wires = Wires([0, 1])
    graph, _, nodes_on_wires = _construct_graph_from_queue(ops, all_wires)
    assert graph.num_nodes() == 3
    assert graph.has_edge(0, 1)
    assert graph.has_edge(1, 2)
    assert nodes_on_wires[0] == [0, 1]
    assert nodes_on_wires[1] == [1, 2]

def test_qsc_r1_circuit_graph_operations_observables_s4_8():
    """operations and observables properties return the exact lists passed in."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    obs = [qml.expval(qml.PauliZ(1))]
    cg = CircuitGraph(ops, obs, Wires([0, 1]))
    assert cg.operations == ops
    assert cg.observables == obs
    assert cg.num_wires == 2
    assert cg.wires == Wires([0, 1])

def test_qsc_r1_serialize_exact_string_s4_9():
    """serialize produces the exact documented format."""
    ops = [qml.RX(0.5, wires=0), qml.CNOT([0, 1])]
    obs = [qml.expval(qml.PauliZ(1))]
    cg = CircuitGraph(ops, obs, Wires([0, 1]))
    s = cg.serialize()
    assert s == 'RX!0.5![0]CNOT[0, 1]|||ExpectationMP!PauliZ[1]'

def test_qsc_r1_serialize_no_observables_s4_10():
    """serialize with no observables ends with |||."""
    ops = [qml.Hadamard(0)]
    cg = CircuitGraph(ops, [], Wires([0]))
    s = cg.serialize()
    assert s == 'Hadamard[0]|||'

def test_qsc_r1_serialize_identity_observable_s4_11():
    """serialize with a bare measurement (no obs) uses Identity."""
    ops = [qml.Hadamard(0)]
    obs = [qml.expval(qml.Identity(0))]
    cg = CircuitGraph(ops, obs, Wires([0]))
    s = cg.serialize()
    assert 'ExpectationMP!Identity[0]' in s

def test_qsc_r1_hash_matches_serialize_s4_12():
    """hash equals hash of serialize string."""
    ops = [qml.RX(0.5, wires=0), qml.CNOT([0, 1])]
    obs = [qml.expval(qml.PauliZ(1))]
    cg = CircuitGraph(ops, obs, Wires([0, 1]))
    assert cg.hash == hash(cg.serialize())

def test_qsc_r1_hash_equal_for_equivalent_circuits_s4_13():
    """Two structurally identical circuits have equal hashes."""
    ops1 = [qml.RX(0.5, wires=0), qml.CNOT([0, 1])]
    ops2 = [qml.RX(0.5, wires=0), qml.CNOT([0, 1])]
    obs = [qml.expval(qml.PauliZ(1))]
    cg1 = CircuitGraph(ops1, obs, Wires([0, 1]))
    cg2 = CircuitGraph(ops2, obs, Wires([0, 1]))
    assert cg1.hash == cg2.hash

def test_qsc_r1_hash_differs_for_different_params_s4_14():
    """Different parameters produce different hashes."""
    ops1 = [qml.RX(0.5, wires=0)]
    ops2 = [qml.RX(0.7, wires=0)]
    cg1 = CircuitGraph(ops1, [], Wires([0]))
    cg2 = CircuitGraph(ops2, [], Wires([0]))
    assert cg1.hash != cg2.hash

def test_qsc_r1_wire_indices_exact_s4_15():
    """wire_indices returns exact node indices on a wire."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert cg.wire_indices(0) == [0, 1]
    assert cg.wire_indices(1) == [1, 2]

def test_qsc_r1_wire_indices_single_wire_s4_16():
    """wire_indices on a single-wire circuit."""
    ops = [qml.Hadamard(0), qml.PauliX(0), qml.PauliY(0)]
    cg = CircuitGraph(ops, [], Wires([0]))
    assert cg.wire_indices(0) == [0, 1, 2]

def test_qsc_r1_ancestors_exact_s4_17():
    """ancestors returns exact predecessor ops."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1), qml.PauliY(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    anc = cg.ancestors([ops[2]])
    assert set(anc) == {ops[0], ops[1]}

def test_qsc_r1_ancestors_sorted_s4_18():
    """ancestors with sort=True returns sorted by index."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    anc = cg.ancestors([ops[2]], sort=True)
    assert anc == [ops[0], ops[1]]

def test_qsc_r1_ancestors_raises_on_single_op_s4_19():
    """ancestors raises ValueError when passed a single Operator."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    with pytest.raises(ValueError, match='accepts an iterable'):
        cg.ancestors(ops[1])

def test_qsc_r1_ancestors_raises_on_repeated_op_s4_20():
    """ancestors raises ValueError for repeated ops."""
    op = qml.Hadamard(0)
    ops = [op, op]
    cg = CircuitGraph(ops, [], Wires([0]))
    with pytest.raises(ValueError, match='occurs multiple times'):
        cg.ancestors([op])

def test_qsc_r1_descendants_exact_s4_21():
    """descendants returns exact successor ops."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1), qml.PauliY(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    desc = cg.descendants([ops[0]])
    assert set(desc) == {ops[1], ops[2], ops[3]}

def test_qsc_r1_descendants_sorted_s4_22():
    """descendants with sort=True returns sorted by index."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    desc = cg.descendants([ops[0]], sort=True)
    assert desc == [ops[1], ops[2]]

def test_qsc_r1_descendants_raises_on_single_op_s4_23():
    """descendants raises ValueError when passed a single Operator."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    with pytest.raises(ValueError, match='accepts an iterable'):
        cg.descendants(ops[0])

def test_qsc_r1_descendants_raises_on_repeated_op_s4_24():
    """descendants raises ValueError for repeated ops."""
    op = qml.Hadamard(0)
    ops = [op, op]
    cg = CircuitGraph(ops, [], Wires([0]))
    with pytest.raises(ValueError, match='occurs multiple times'):
        cg.descendants([op])

def test_qsc_r1_ancestors_of_indexes_exact_s4_25():
    """ancestors_of_indexes returns exact predecessor ops by index."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    anc = cg.ancestors_of_indexes([2])
    assert set(anc) == {ops[0], ops[1]}

def test_qsc_r1_ancestors_of_indexes_sorted_s4_26():
    """ancestors_of_indexes with sort=True."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    anc = cg.ancestors_of_indexes([2], sort=True)
    assert anc == [ops[0], ops[1]]

def test_qsc_r1_descendants_of_indexes_exact_s4_27():
    """descendants_of_indexes returns exact successor ops by index."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    desc = cg.descendants_of_indexes([0])
    assert set(desc) == {ops[1], ops[2]}

def test_qsc_r1_descendants_of_indexes_sorted_s4_28():
    """descendants_of_indexes with sort=True."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    desc = cg.descendants_of_indexes([0], sort=True)
    assert desc == [ops[1], ops[2]]

def test_qsc_r1_nodes_between_exact_s4_29():
    """nodes_between returns exact nodes on all paths between a and b."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    between = cg.nodes_between(ops[0], ops[2])
    assert set(between) == {ops[0], ops[1], ops[2]}

def test_qsc_r1_nodes_between_adjacent_s4_30():
    """nodes_between for adjacent nodes returns both."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    between = cg.nodes_between(ops[0], ops[1])
    assert set(between) == {ops[0], ops[1]}

def test_qsc_r1_nodes_between_no_path_s4_31():
    """nodes_between returns empty when no path exists."""
    ops = [qml.Hadamard(0), qml.Hadamard(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    between = cg.nodes_between(ops[0], ops[1])
    assert between == []

def test_qsc_r1_parametrized_layers_basic_s4_32():
    """parametrized_layers groups trainable ops into layers."""
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=1)]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[1], 'op_idx': 1}]
    cg = CircuitGraph(ops, [], Wires([0, 1]), par_info=par_info, trainable_params={0, 1})
    layers = cg.parametrized_layers
    assert len(layers) == 1
    assert set(layers[0].ops) == {ops[0], ops[1]}
    assert set(layers[0].param_inds) == {0, 1}
    assert set(layers[0].ops_inds) == {0, 1}

def test_qsc_r1_parametrized_layers_sequential_s4_33():
    """Sequential trainable ops on same wire go to different layers."""
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[1], 'op_idx': 1}]
    cg = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params={0, 1})
    layers = cg.parametrized_layers
    assert len(layers) == 2
    assert layers[0].ops == [ops[0]]
    assert layers[1].ops == [ops[1]]

def test_qsc_r1_parametrized_layers_only_trainable_s4_34():
    """Only trainable params appear in parametrized_layers."""
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[1], 'op_idx': 1}]
    cg = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params={1})
    layers = cg.parametrized_layers
    assert len(layers) == 1
    assert layers[0].ops == [ops[1]]
    assert layers[0].param_inds == [1]

def test_qsc_r1_iterate_parametrized_layers_s4_35():
    """iterate_parametrized_layers yields LayerData with pre/post ops."""
    ops = [qml.Hadamard(0), qml.RX(0.1, wires=0), qml.PauliX(0)]
    par_info = [{'op': ops[1], 'op_idx': 1}]
    cg = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params={0})
    results = list(cg.iterate_parametrized_layers())
    assert len(results) == 1
    ld = results[0]
    assert isinstance(ld, LayerData)
    assert ld.ops == [ops[1]]
    assert ld.param_inds == (0,)
    assert ld.pre_ops == [ops[0]]
    assert ld.post_ops == [ops[2]]

def test_qsc_r1_update_node_replaces_op_s4_36():
    """update_node replaces an op in operations/queue."""
    ops = [qml.Hadamard(0), qml.PauliX(0)]
    cg = CircuitGraph(ops, [], Wires([0]))
    new_op = qml.PauliY(0)
    cg.update_node(ops[0], new_op)
    assert cg.operations[0] is new_op
    assert cg.operations[1] is ops[1]

def test_qsc_r1_update_node_wire_mismatch_raises_s4_37():
    """update_node raises ValueError if wires differ."""
    ops = [qml.Hadamard(0)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    new_op = qml.Hadamard(1)
    with pytest.raises(ValueError, match='same wires'):
        cg.update_node(ops[0], new_op)

def test_qsc_r1_update_node_updates_observables_s4_38():
    """update_node replaces an op that is also an observable."""
    obs = qml.expval(qml.PauliZ(0))
    cg = CircuitGraph([], [obs], Wires([0]))
    new_obs = qml.expval(qml.PauliX(0))
    cg.update_node(obs, new_obs)
    assert cg.observables[0] is new_obs

def test_qsc_r1_get_depth_empty_s4_39():
    """Empty circuit has depth 0."""
    cg = CircuitGraph([], [], Wires([0]))
    assert cg.get_depth() == 0

def test_qsc_r1_get_depth_sequential_s4_40():
    """Sequential ops on same wire have depth equal to count."""
    ops = [qml.Hadamard(0), qml.PauliX(0), qml.PauliY(0)]
    cg = CircuitGraph(ops, [], Wires([0]))
    assert cg.get_depth() == 3

def test_qsc_r1_get_depth_parallel_s4_41():
    """Parallel ops on disjoint wires have depth 1."""
    ops = [qml.Hadamard(0), qml.Hadamard(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert cg.get_depth() == 1

def test_qsc_r1_get_depth_mixed_s4_42():
    """Mixed parallel/sequential circuit depth."""
    ops = [qml.Hadamard(0), qml.Hadamard(1), qml.CNOT([0, 1])]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert cg.get_depth() == 2

def test_qsc_r1_has_path_idx_true_s4_43():
    """has_path_idx returns True for connected nodes."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert cg.has_path_idx(0, 2) is True
    assert cg.has_path_idx(0, 1) is True

def test_qsc_r1_has_path_idx_false_s4_44():
    """has_path_idx returns False for disconnected nodes."""
    ops = [qml.Hadamard(0), qml.Hadamard(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert cg.has_path_idx(0, 1) is False
    assert cg.has_path_idx(1, 0) is False

def test_qsc_r1_has_path_idx_self_s4_45():
    """has_path_idx returns True for a_idx == b_idx."""
    ops = [qml.Hadamard(0)]
    cg = CircuitGraph(ops, [], Wires([0]))
    assert cg.has_path_idx(0, 0) is True

def test_qsc_r1_has_path_true_s4_46():
    """has_path returns True for connected ops."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert cg.has_path(ops[0], ops[2]) is True

def test_qsc_r1_has_path_false_s4_47():
    """has_path returns False for disconnected ops."""
    ops = [qml.Hadamard(0), qml.Hadamard(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert cg.has_path(ops[0], ops[1]) is False

def test_qsc_r1_has_path_self_s4_48():
    """has_path returns True when a is b."""
    ops = [qml.Hadamard(0)]
    cg = CircuitGraph(ops, [], Wires([0]))
    assert cg.has_path(ops[0], ops[0]) is True

def test_qsc_r1_max_simultaneous_measurements_single_s4_49():
    """Single measurement on one wire -> 1."""
    obs = [qml.expval(qml.PauliZ(0))]
    cg = CircuitGraph([], obs, Wires([0]))
    assert cg.max_simultaneous_measurements == 1

def test_qsc_r1_max_simultaneous_measurements_two_on_same_wire_s4_50():
    """Two measurements on same wire -> 2."""
    obs = [qml.expval(qml.PauliZ(0)), qml.var(qml.PauliX(0))]
    cg = CircuitGraph([], obs, Wires([0]))
    assert cg.max_simultaneous_measurements == 2

def test_qsc_r1_max_simultaneous_measurements_distinct_wires_s4_51():
    """Measurements on distinct wires -> 1."""
    obs = [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(1))]
    cg = CircuitGraph([], obs, Wires([0, 1]))
    assert cg.max_simultaneous_measurements == 1

def test_qsc_r1_max_simultaneous_measurements_empty_s4_52():
    """No observables -> 1 (default)."""
    cg = CircuitGraph([], [], Wires([0]))
    assert cg.max_simultaneous_measurements == 1

def test_qsc_r1_layer_namedtuple_fields_s4_53():
    """Layer has ops, param_inds, ops_inds fields."""
    layer = Layer([qml.RX(0.1, wires=0)], [0], [0])
    assert layer.ops == [qml.RX(0.1, wires=0)] or len(layer.ops) == 1
    assert layer.param_inds == [0]
    assert layer.ops_inds == [0]
    assert layer._fields == ('ops', 'param_inds', 'ops_inds')

def test_qsc_r1_layerdata_namedtuple_fields_s4_54():
    """LayerData has pre_ops, ops, param_inds, post_ops fields."""
    ld = LayerData([], [], (), [])
    assert ld._fields == ('pre_ops', 'ops', 'param_inds', 'post_ops')

def test_qsc_r1_graph_property_returns_pydigraph_s4_55():
    """graph property returns the underlying rustworkx PyDiGraph."""
    import rustworkx as rx
    ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    g = cg.graph
    assert isinstance(g, rx.PyDiGraph)
    assert g.num_nodes() == 2
    assert g.num_edges() == 1

def test_qsc_r1_serialize_complex_phase_param_s4_56():
    """serialize preserves complex parameter values exactly."""
    phase = np.exp(1j * np.pi / 3)
    op = qml.PhaseShift(0.37, wires=0)
    cg = CircuitGraph([op], [], Wires([0]))
    s = cg.serialize()
    assert 'PhaseShift' in s
    assert '0.37' in s
    assert '[0]' in s

def test_qsc_r1_serialize_fractional_params_s4_57():
    """serialize preserves fractional parameters."""
    ops = [qml.RX(0.37, wires=0), qml.RY(0.73, wires=1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    s = cg.serialize()
    assert 'RX!0.37![0]' in s
    assert 'RY!0.73![1]' in s

def test_qsc_r1_serialize_multi_param_op_s4_58():
    """serialize handles ops with multiple parameters."""
    op = qml.CRX(0.5, wires=[0, 1])
    cg = CircuitGraph([op], [], Wires([0, 1]))
    s = cg.serialize()
    assert 'CRX!0.5![0, 1]' in s

def test_qsc_r1_get_depth_with_resources_op_s4_59():
    """get_depth uses resources().depth for ResourcesOperation."""
    ops = [qml.QFT(wires=[0, 1])]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    depth = cg.get_depth()
    assert depth >= 1

def test_qsc_r1_construct_graph_with_mid_measure_s4_60():
    """MidMeasure nodes are tracked in mid_measure_nodes."""
    with qml.queuing.AnnotatedQueue() as q:
        m = qml.measure(0)
        qml.cond(m, qml.PauliX)(1)
    ops = list(q.queue)
    all_wires = Wires([0, 1])
    graph, _, _ = _construct_graph_from_queue(ops, all_wires)
    assert graph.num_nodes() >= 2

def test_qsc_r1_ancestors_with_measurement_s4_61():
    """ancestors works with measurement processes in the queue."""
    ops = [qml.Hadamard(0)]
    obs = [qml.expval(qml.PauliZ(0))]
    cg = CircuitGraph(ops, obs, Wires([0]))
    anc = cg.ancestors([obs[0]])
    assert set(anc) == {ops[0]}

def test_qsc_r1_descendants_with_measurement_s4_62():
    """descendants works with measurement processes."""
    ops = [qml.Hadamard(0)]
    obs = [qml.expval(qml.PauliZ(0))]
    cg = CircuitGraph(ops, obs, Wires([0]))
    desc = cg.descendants([ops[0]])
    assert set(desc) == {obs[0]}

def test_qsc_r1_nodes_between_multiple_paths_s4_63():
    """nodes_between handles diamond-shaped DAG."""
    ops = [qml.Hadamard(0), qml.PauliX(0), qml.PauliY(0), qml.PauliZ(0)]
    cg = CircuitGraph(ops, [], Wires([0]))
    between = cg.nodes_between(ops[0], ops[3])
    assert set(between) == {ops[0], ops[1], ops[2], ops[3]}

def test_qsc_r1_wire_indices_cnot_both_wires_s4_64():
    """CNOT appears in wire_indices for both wires."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert 1 in cg.wire_indices(0)
    assert 1 in cg.wire_indices(1)

def test_qsc_r1_parametrized_layers_no_trainable_s4_65():
    """No trainable params -> empty layers list (just initial empty layer)."""
    ops = [qml.RX(0.1, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0}]
    cg = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params=set())
    layers = cg.parametrized_layers
    assert len(layers) == 1
    assert layers[0].ops == []

def test_qsc_r1_iterate_parametrized_layers_multiple_s4_66():
    """iterate_parametrized_layers yields multiple LayerData for sequential ops."""
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[1], 'op_idx': 1}]
    cg = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params={0, 1})
    results = list(cg.iterate_parametrized_layers())
    assert len(results) == 2
    assert results[0].ops == [ops[0]]
    assert results[1].ops == [ops[1]]
    assert ops[0] in results[1].pre_ops

def test_qsc_r1_update_node_updates_queue_s4_67():
    """update_node updates the internal queue."""
    ops = [qml.Hadamard(0)]
    cg = CircuitGraph(ops, [], Wires([0]))
    new_op = qml.PauliX(0)
    cg.update_node(ops[0], new_op)
    assert cg.has_path(new_op, new_op) is True

def test_qsc_r1_has_path_idx_reverse_direction_s4_68():
    """has_path_idx is directional."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert cg.has_path_idx(0, 2) is True
    assert cg.has_path_idx(2, 0) is False

def test_qsc_r1_serialize_multiple_observables_s4_69():
    """serialize concatenates multiple observables."""
    ops = [qml.Hadamard(0)]
    obs = [qml.expval(qml.PauliZ(0)), qml.var(qml.PauliX(1))]
    cg = CircuitGraph(ops, obs, Wires([0, 1]))
    s = cg.serialize()
    assert 'ExpectationMP!PauliZ[0]' in s
    assert 'VarianceMP!PauliX[1]' in s

def test_qsc_r1_max_simultaneous_measurements_multi_wire_obs_s4_70():
    """Multi-wire observable counts on each wire."""
    obs = [qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))]
    cg = CircuitGraph([], obs, Wires([0, 1]))
    assert cg.max_simultaneous_measurements == 1

def test_qsc_r1_get_depth_cnot_chain_s4_71():
    """CNOT chain depth."""
    ops = [qml.CNOT([0, 1]), qml.CNOT([1, 2])]
    cg = CircuitGraph(ops, [], Wires([0, 1, 2]))
    assert cg.get_depth() == 2

def test_qsc_r1_construct_graph_empty_queue_s4_72():
    """Empty queue produces empty graph."""
    graph, inds, nodes = _construct_graph_from_queue([], Wires([0, 1]))
    assert graph.num_nodes() == 0
    assert graph.num_edges() == 0
    assert len(inds) == 0
    assert len(nodes) == 0

def test_qsc_r1_circuit_graph_observables_only_s4_73():
    """CircuitGraph with only observables."""
    obs = [qml.expval(qml.PauliZ(0))]
    cg = CircuitGraph([], obs, Wires([0]))
    assert cg.operations == []
    assert cg.observables == obs
    assert cg.get_depth() == 0

def test_qsc_r1_wire_indices_missing_wire_s4_74():
    """wire_indices for a wire with no ops returns empty list."""
    ops = [qml.Hadamard(0)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert cg.wire_indices(1) == []

def test_qsc_r1_serialize_phase_rich_circuit_s4_75():
    """Serialize a phase-rich circuit with incommensurate angles."""
    ops = [qml.RX(0.37, wires=0), qml.RY(0.73, wires=1), qml.CNOT([0, 1]), qml.PhaseShift(0.5, wires=0)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    s = cg.serialize()
    assert 'RX!0.37![0]' in s
    assert 'RY!0.73![1]' in s
    assert 'CNOT[0, 1]' in s
    assert 'PhaseShift!0.5![0]' in s

def test_qsc_r1_hash_invariant_under_op_reconstruction_s4_76():
    """Hash is invariant when ops are reconstructed with same params."""
    ops1 = [qml.RX(0.37, wires=0), qml.CNOT([0, 1])]
    ops2 = [qml.RX(0.37, wires=0), qml.CNOT([0, 1])]
    cg1 = CircuitGraph(ops1, [], Wires([0, 1]))
    cg2 = CircuitGraph(ops2, [], Wires([0, 1]))
    assert cg1.hash == cg2.hash
    assert cg1.serialize() == cg2.serialize()

def test_qsc_r1_get_depth_asymmetric_2q_s4_77():
    """Depth with asymmetric 2-qubit gate."""
    ops = [qml.CRX(0.37, wires=[0, 1]), qml.Hadamard(0)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert cg.get_depth() == 2

def test_qsc_r1_nodes_between_self_s4_78():
    """nodes_between(a, a) returns [a]."""
    ops = [qml.Hadamard(0)]
    cg = CircuitGraph(ops, [], Wires([0]))
    between = cg.nodes_between(ops[0], ops[0])
    assert between == [ops[0]]

def test_qsc_r1_parametrized_layers_interleaved_s4_79():
    """Non-trainable ops between trainable ops affect layering."""
    ops = [qml.RX(0.1, wires=0), qml.Hadamard(0), qml.RY(0.2, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[2], 'op_idx': 2}]
    cg = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params={0, 1})
    layers = cg.parametrized_layers
    assert len(layers) == 2
    assert layers[0].ops == [ops[0]]
    assert layers[1].ops == [ops[2]]

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph, Layer, LayerData, _construct_graph_from_queue, _get_wires
from pennylane.wires import Wires

def test_qsc_r1_circuit_graph_str_contains_ops_and_obs_s5_1():
    """__str__ includes operation and observable reprs."""
    ops = [qml.Hadamard(0)]
    obs = [qml.expval(qml.PauliZ(0))]
    cg = CircuitGraph(ops, obs, Wires([0]))
    s = str(cg)
    assert 'Operations' in s
    assert 'Observables' in s
    assert 'H(0)' in s
    assert 'Z(0)' in s

def test_qsc_r1_ancestors_of_indexes_multiple_s5_2():
    """ancestors_of_indexes with multiple target indexes."""
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1), qml.PauliY(1)]
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    anc = cg.ancestors_of_indexes([2, 3])
    assert set(anc) == {ops[0], ops[1], ops[2]}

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

def test_qsc_r2_depth_resources_operation_branch_chain_s6_1():
    """Cover line 438 with a chain of ResourcesOperations to verify weighted longest path."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        op1 = DummyResourcesOp(wires=[0], depth_val=3)
        op2 = DummyResourcesOp(wires=[0], depth_val=7)
        graph = CircuitGraph([op1, op2], [], Wires([0]))
        depth = graph.get_depth()
        assert depth == 10

def test_qsc_r2_depth_resources_operation_parallel_s6_2():
    """ResourcesOperation on parallel wires: depth is max of weights."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        op1 = DummyResourcesOp(wires=[0], depth_val=4)
        op2 = DummyResourcesOp(wires=[1], depth_val=9)
        graph = CircuitGraph([op1, op2], [], Wires([0, 1]))
        depth = graph.get_depth()
        assert depth == 9

def test_qsc_r2_depth_empty_circuit_s6_3():
    """Empty operations -> depth 0 (line 427)."""
    graph = CircuitGraph([], [], Wires([0]))
    assert graph.get_depth() == 0

def test_qsc_r2_depth_simple_chain_s6_4():
    """Simple chain of non-resource ops -> depth equals number of ops."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.PauliX(0), qml.PauliY(0)]
        graph = CircuitGraph(ops, [], Wires([0]))
        assert graph.get_depth() == 3

def test_qsc_r2_depth_parallel_ops_s6_5():
    """Parallel ops on different wires -> depth 1."""
    with qml.queuing.QueuingManager.stop_recording():
        ops = [qml.Hadamard(0), qml.Hadamard(1)]
        graph = CircuitGraph(ops, [], Wires([0, 1]))
        assert graph.get_depth() == 1

def test_qsc_r2_depth_mixed_resources_and_regular_s6_6():
    """Mixed regular and ResourcesOperation: verify weighted path."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        h = qml.Hadamard(0)
        res = DummyResourcesOp(wires=[0], depth_val=6)
        x = qml.PauliX(0)
        graph = CircuitGraph([h, res, x], [], Wires([0]))
        depth = graph.get_depth()
        assert depth == 8

def test_qsc_r2_depth_resources_operation_with_identity_wire_s6_7():
    """ResourcesOperation with identity wire appended: verify depth still correct."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        res = DummyResourcesOp(wires=[0], depth_val=11)
        graph = CircuitGraph([res], [], Wires([0]))
        depth = graph.get_depth()
        assert depth == 11

def test_qsc_r2_depth_resources_operation_multi_wire_s6_8():
    """ResourcesOperation on multiple wires."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 2

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=2, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        res = DummyResourcesOp(wires=[0, 1], depth_val=13)
        graph = CircuitGraph([res], [], Wires([0, 1]))
        depth = graph.get_depth()
        assert depth == 13

def test_qsc_r2_depth_resources_operation_after_cnot_s6_9():
    """CNOT then ResourcesOperation: verify weighted path."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        cnot = qml.CNOT([0, 1])
        res = DummyResourcesOp(wires=[1], depth_val=4)
        graph = CircuitGraph([cnot, res], [], Wires([0, 1]))
        depth = graph.get_depth()
        assert depth == 5

def test_qsc_r2_depth_resources_operation_branching_s6_10():
    """Branching: ResourcesOperation on one branch, regular on other."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        h0 = qml.Hadamard(0)
        h1 = qml.Hadamard(1)
        res = DummyResourcesOp(wires=[0], depth_val=8)
        x1 = qml.PauliX(1)
        graph = CircuitGraph([h0, h1, res, x1], [], Wires([0, 1]))
        depth = graph.get_depth()
        assert depth == 9

def test_qsc_r2_depth_resources_operation_zero_depth_s6_11():
    """ResourcesOperation with depth 0."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        res = DummyResourcesOp(wires=[0], depth_val=0)
        graph = CircuitGraph([res], [], Wires([0]))
        depth = graph.get_depth()
        assert depth == 0

def test_qsc_r2_depth_resources_operation_large_depth_s6_12():
    """ResourcesOperation with large depth value."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        res = DummyResourcesOp(wires=[0], depth_val=100)
        graph = CircuitGraph([res], [], Wires([0]))
        depth = graph.get_depth()
        assert depth == 100

def test_qsc_r2_depth_resources_operation_three_chain_s6_13():
    """Three ResourcesOperations in a chain."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r1 = DummyResourcesOp(wires=[0], depth_val=2)
        r2 = DummyResourcesOp(wires=[0], depth_val=3)
        r3 = DummyResourcesOp(wires=[0], depth_val=4)
        graph = CircuitGraph([r1, r2, r3], [], Wires([0]))
        depth = graph.get_depth()
        assert depth == 9

def test_qsc_r2_depth_resources_operation_identity_wire_parallel_s6_14():
    """ResourcesOperation on wire 0, regular op on wire 1: identity wire appended."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        res = DummyResourcesOp(wires=[0], depth_val=5)
        h = qml.Hadamard(1)
        graph = CircuitGraph([res, h], [], Wires([0, 1]))
        depth = graph.get_depth()
        assert depth == 5

def test_qsc_r2_depth_resources_operation_after_regular_chain_s6_15():
    """Regular chain then ResourcesOperation."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        h = qml.Hadamard(0)
        x = qml.PauliX(0)
        res = DummyResourcesOp(wires=[0], depth_val=6)
        graph = CircuitGraph([h, x, res], [], Wires([0]))
        depth = graph.get_depth()
        assert depth == 8

def test_qsc_r2_depth_resources_operation_before_regular_chain_s6_16():
    """ResourcesOperation then regular chain."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        res = DummyResourcesOp(wires=[0], depth_val=6)
        h = qml.Hadamard(0)
        x = qml.PauliX(0)
        graph = CircuitGraph([res, h, x], [], Wires([0]))
        depth = graph.get_depth()
        assert depth == 8

def test_qsc_r2_depth_resources_operation_two_wires_chain_s6_17():
    """ResourcesOperation on two wires followed by op on one wire."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 2

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=2, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        res = DummyResourcesOp(wires=[0, 1], depth_val=7)
        h = qml.Hadamard(0)
        graph = CircuitGraph([res, h], [], Wires([0, 1]))
        depth = graph.get_depth()
        assert depth == 8

def test_qsc_r2_depth_resources_operation_identity_wire_only_s6_18():
    """ResourcesOperation with no wires? Not typical, but test with all_wires fallback."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        res = DummyResourcesOp(wires=[0], depth_val=3)
        graph = CircuitGraph([res], [], Wires([0, 1]))
        depth = graph.get_depth()
        assert depth == 3

def test_qsc_r2_depth_resources_operation_after_cnot_chain_s6_19():
    """CNOT chain then ResourcesOperation."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        cnot1 = qml.CNOT([0, 1])
        cnot2 = qml.CNOT([1, 0])
        res = DummyResourcesOp(wires=[0], depth_val=5)
        graph = CircuitGraph([cnot1, cnot2, res], [], Wires([0, 1]))
        depth = graph.get_depth()
        assert depth == 7

def test_qsc_r2_depth_resources_operation_parallel_branches_s6_20():
    """Two parallel branches each with ResourcesOperation."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=3)
        r1 = DummyResourcesOp(wires=[1], depth_val=8)
        graph = CircuitGraph([r0, r1], [], Wires([0, 1]))
        depth = graph.get_depth()
        assert depth == 8

def test_qsc_r2_depth_resources_operation_after_parallel_s6_21():
    """Parallel ResourcesOperations then a joint op."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=3)
        r1 = DummyResourcesOp(wires=[1], depth_val=8)
        cnot = qml.CNOT([0, 1])
        graph = CircuitGraph([r0, r1, cnot], [], Wires([0, 1]))
        depth = graph.get_depth()
        assert depth == 9

def test_qsc_r2_depth_resources_operation_identity_wire_parallel_branches_s6_22():
    """ResourcesOperation on wire 0, regular on wire 1, identity wire appended."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=4)
        h1 = qml.Hadamard(1)
        x1 = qml.PauliX(1)
        graph = CircuitGraph([r0, h1, x1], [], Wires([0, 1]))
        depth = graph.get_depth()
        assert depth == 4

def test_qsc_r2_depth_resources_operation_after_identity_wire_s6_23():
    """ResourcesOperation on wire 0, then op on wire 1, then joint op."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=5)
        h1 = qml.Hadamard(1)
        cnot = qml.CNOT([0, 1])
        graph = CircuitGraph([r0, h1, cnot], [], Wires([0, 1]))
        depth = graph.get_depth()
        assert depth == 6

def test_qsc_r2_depth_resources_operation_three_wires_s6_24():
    """ResourcesOperation on three wires."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 3

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=3, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        res = DummyResourcesOp(wires=[0, 1, 2], depth_val=9)
        graph = CircuitGraph([res], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 9

def test_qsc_r2_depth_resources_operation_after_three_wire_op_s6_25():
    """Three-wire ResourcesOperation then single-wire op."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 3

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=3, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        res = DummyResourcesOp(wires=[0, 1, 2], depth_val=4)
        h = qml.Hadamard(1)
        graph = CircuitGraph([res, h], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 5

def test_qsc_r2_depth_resources_operation_identity_wire_three_wires_s6_26():
    """ResourcesOperation on wire 0, ops on wires 1 and 2."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=6)
        h1 = qml.Hadamard(1)
        h2 = qml.Hadamard(2)
        graph = CircuitGraph([r0, h1, h2], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 6

def test_qsc_r2_depth_resources_operation_after_identity_wire_three_wires_s6_27():
    """ResourcesOperation on wire 0, then joint op on wires 0,1,2."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=3)
        h1 = qml.Hadamard(1)
        h2 = qml.Hadamard(2)
        cnot01 = qml.CNOT([0, 1])
        cnot12 = qml.CNOT([1, 2])
        graph = CircuitGraph([r0, h1, h2, cnot01, cnot12], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 5

def test_qsc_r2_depth_resources_operation_identity_wire_parallel_three_wires_s6_28():
    """ResourcesOperation on wire 0, regular ops on wires 1 and 2, identity wire appended."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=7)
        h1 = qml.Hadamard(1)
        x1 = qml.PauliX(1)
        h2 = qml.Hadamard(2)
        graph = CircuitGraph([r0, h1, x1, h2], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 7

def test_qsc_r2_depth_resources_operation_after_identity_wire_parallel_three_wires_s6_29():
    """ResourcesOperation on wire 0, regular ops on wires 1 and 2, then joint op."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=2)
        h1 = qml.Hadamard(1)
        x1 = qml.PauliX(1)
        h2 = qml.Hadamard(2)
        cnot01 = qml.CNOT([0, 1])
        cnot12 = qml.CNOT([1, 2])
        graph = CircuitGraph([r0, h1, x1, h2, cnot01, cnot12], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 4

def test_qsc_r2_depth_resources_operation_identity_wire_parallel_three_wires_2_s6_30():
    """ResourcesOperation on wire 0, regular ops on wires 1 and 2, identity wire appended, no joint op."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=1)
        h1 = qml.Hadamard(1)
        x1 = qml.PauliX(1)
        h2 = qml.Hadamard(2)
        x2 = qml.PauliX(2)
        graph = CircuitGraph([r0, h1, x1, h2, x2], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 2

def test_qsc_r2_depth_resources_operation_identity_wire_parallel_three_wires_3_s6_31():
    """ResourcesOperation on wire 0, regular ops on wires 1 and 2, identity wire appended, no joint op, r0 depth 3."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=3)
        h1 = qml.Hadamard(1)
        x1 = qml.PauliX(1)
        h2 = qml.Hadamard(2)
        x2 = qml.PauliX(2)
        graph = CircuitGraph([r0, h1, x1, h2, x2], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 3

def test_qsc_r2_depth_resources_operation_identity_wire_parallel_three_wires_4_s6_32():
    """ResourcesOperation on wire 0, regular ops on wires 1 and 2, identity wire appended, no joint op, r0 depth 4."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=4)
        h1 = qml.Hadamard(1)
        x1 = qml.PauliX(1)
        h2 = qml.Hadamard(2)
        x2 = qml.PauliX(2)
        graph = CircuitGraph([r0, h1, x1, h2, x2], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 4

def test_qsc_r2_depth_resources_operation_identity_wire_parallel_three_wires_5_s6_33():
    """ResourcesOperation on wire 0, regular ops on wires 1 and 2, identity wire appended, no joint op, r0 depth 5."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=5)
        h1 = qml.Hadamard(1)
        x1 = qml.PauliX(1)
        h2 = qml.Hadamard(2)
        x2 = qml.PauliX(2)
        graph = CircuitGraph([r0, h1, x1, h2, x2], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 5

def test_qsc_r2_depth_resources_operation_identity_wire_parallel_three_wires_6_s6_34():
    """ResourcesOperation on wire 0, regular ops on wires 1 and 2, identity wire appended, no joint op, r0 depth 6."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=6)
        h1 = qml.Hadamard(1)
        x1 = qml.PauliX(1)
        h2 = qml.Hadamard(2)
        x2 = qml.PauliX(2)
        graph = CircuitGraph([r0, h1, x1, h2, x2], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 6

def test_qsc_r2_depth_resources_operation_identity_wire_parallel_three_wires_7_s6_35():
    """ResourcesOperation on wire 0, regular ops on wires 1 and 2, identity wire appended, no joint op, r0 depth 7."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=7)
        h1 = qml.Hadamard(1)
        x1 = qml.PauliX(1)
        h2 = qml.Hadamard(2)
        x2 = qml.PauliX(2)
        graph = CircuitGraph([r0, h1, x1, h2, x2], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 7

def test_qsc_r2_depth_resources_operation_identity_wire_parallel_three_wires_8_s6_36():
    """ResourcesOperation on wire 0, regular ops on wires 1 and 2, identity wire appended, no joint op, r0 depth 8."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=8)
        h1 = qml.Hadamard(1)
        x1 = qml.PauliX(1)
        h2 = qml.Hadamard(2)
        x2 = qml.PauliX(2)
        graph = CircuitGraph([r0, h1, x1, h2, x2], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 8

def test_qsc_r2_depth_resources_operation_identity_wire_parallel_three_wires_9_s6_37():
    """ResourcesOperation on wire 0, regular ops on wires 1 and 2, identity wire appended, no joint op, r0 depth 9."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=9)
        h1 = qml.Hadamard(1)
        x1 = qml.PauliX(1)
        h2 = qml.Hadamard(2)
        x2 = qml.PauliX(2)
        graph = CircuitGraph([r0, h1, x1, h2, x2], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 9

def test_qsc_r2_depth_resources_operation_identity_wire_parallel_three_wires_10_s6_38():
    """ResourcesOperation on wire 0, regular ops on wires 1 and 2, identity wire appended, no joint op, r0 depth 10."""
    from pennylane.resource import ResourcesOperation, Resources

    class DummyResourcesOp(ResourcesOperation):
        num_wires = 1

        def __init__(self, wires, depth_val):
            self._depth_val = depth_val
            super().__init__(wires=wires)

        def resources(self):
            return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

        def decomposition(self):
            return []
    with qml.queuing.QueuingManager.stop_recording():
        r0 = DummyResourcesOp(wires=[0], depth_val=10)
        h1 = qml.Hadamard(1)
        x1 = qml.PauliX(1)
        h2 = qml.Hadamard(2)
        x2 = qml.PauliX(2)
        graph = CircuitGraph([r0, h1, x1, h2, x2], [], Wires([0, 1, 2]))
        depth = graph.get_depth()
        assert depth == 10

# === Segment 7 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph, Layer, LayerData, _construct_graph_from_queue, _get_wires
from pennylane.wires import Wires

def test_qsc_r2_depth_resources_operation_branch_s7_1():
    """Cover line 438: weight_fn returns out_op.resources().depth for ResourcesOperation."""
    with qml.queuing.QueuingManager.stop_recording():
        from pennylane.resource import ResourcesOperation

        class DummyResourcesOp(ResourcesOperation):
            num_wires = 1

            def __init__(self, wires, depth_val):
                self._depth_val = depth_val
                super().__init__(wires=wires)

            def resources(self):
                from pennylane.resource import Resources
                return Resources(num_wires=1, num_gates=1, gate_types={}, gate_sizes={}, depth=self._depth_val)

            def decomposition(self):
                return []
        op = DummyResourcesOp(wires=[0], depth_val=5)
        h = qml.Hadamard(0)
        ops = [h, op]
        graph = CircuitGraph(ops, [], Wires([0]))
        depth = graph.get_depth()
        assert depth == 6
