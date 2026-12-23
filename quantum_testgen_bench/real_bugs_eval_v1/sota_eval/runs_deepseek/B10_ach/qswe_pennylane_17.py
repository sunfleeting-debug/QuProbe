# === Segment 0 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph, Layer, LayerData
from pennylane.wires import Wires

def _make_graph(ops, obs=None, wires=None, par_info=None, trainable_params=None):
    obs = obs or []
    if wires is None:
        wires = Wires.all_wires([op.wires for op in ops + obs])
    return CircuitGraph(ops, obs, wires, par_info=par_info, trainable_params=trainable_params)

def test_circuit_graph_basic_attributes_s0_1():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    obs = [qml.expval(qml.PauliZ(1))]
    graph = _make_graph(ops, obs, wires=Wires([0, 1]))
    assert graph.operations == ops
    assert graph.observables == obs
    assert graph.num_wires == 2
    assert graph.wires == Wires([0, 1])
    assert graph.graph is not None

def test_circuit_graph_str_contains_operations_and_observables_s0_2():
    ops = [qml.Hadamard(0)]
    obs = [qml.expval(qml.PauliZ(0))]
    graph = _make_graph(ops, obs, wires=Wires([0]))
    s = str(graph)
    assert 'Operations' in s
    assert 'Observables' in s
    assert 'H(0)' in s
    assert 'Z(0)' in s

def test_circuit_graph_serialize_and_hash_s0_3():
    ops = [qml.RX(0.5, wires=0), qml.CNOT([0, 1])]
    obs = [qml.expval(qml.PauliZ(1))]
    graph = _make_graph(ops, obs, wires=Wires([0, 1]))
    serialized = graph.serialize()
    assert isinstance(serialized, str)
    assert 'RX' in serialized
    assert 'CNOT' in serialized
    assert '|||' in serialized
    assert graph.hash == hash(serialized)

def test_circuit_graph_serialize_identity_observable_s0_4():
    ops = [qml.Hadamard(0)]
    obs = [qml.expval(qml.Identity(0))]
    graph = _make_graph(ops, obs, wires=Wires([0]))
    serialized = graph.serialize()
    assert 'Identity' in serialized

def test_wire_indices_returns_nodes_on_wire_s0_5():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    wire0_nodes = graph.wire_indices(0)
    wire1_nodes = graph.wire_indices(1)
    assert len(wire0_nodes) == 2
    assert len(wire1_nodes) == 2

def test_ancestors_of_operator_s0_6():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    anc = graph.ancestors([ops[2]])
    assert ops[0] in anc
    assert ops[1] in anc
    assert ops[2] not in anc

def test_ancestors_sorted_s0_7():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    anc = graph.ancestors([ops[2]], sort=True)
    assert anc == [ops[0], ops[1]]

def test_ancestors_rejects_single_operator_s0_8():
    ops = [qml.Hadamard(0)]
    graph = _make_graph(ops, wires=Wires([0]))
    with pytest.raises(ValueError, match='accepts an iterable'):
        graph.ancestors(ops[0])

def test_ancestors_rejects_repeated_operator_s0_9():
    op = qml.Hadamard(0)
    ops = [op, op]
    graph = _make_graph(ops, wires=Wires([0]))
    with pytest.raises(ValueError, match='occurs multiple times'):
        graph.ancestors([op])

def test_ancestors_of_indexes_s0_10():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    anc = graph.ancestors_of_indexes([2], sort=True)
    assert anc == [ops[0], ops[1]]

def test_descendants_of_operator_s0_11():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    desc = graph.descendants([ops[0]])
    assert ops[1] in desc
    assert ops[2] in desc
    assert ops[0] not in desc

def test_descendants_sorted_s0_12():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    desc = graph.descendants([ops[0]], sort=True)
    assert desc == [ops[1], ops[2]]

def test_descendants_rejects_single_operator_s0_13():
    ops = [qml.Hadamard(0)]
    graph = _make_graph(ops, wires=Wires([0]))
    with pytest.raises(ValueError, match='accepts an iterable'):
        graph.descendants(ops[0])

def test_descendants_rejects_repeated_operator_s0_14():
    op = qml.Hadamard(0)
    ops = [op, op]
    graph = _make_graph(ops, wires=Wires([0]))
    with pytest.raises(ValueError, match='occurs multiple times'):
        graph.descendants([op])

def test_descendants_of_indexes_s0_15():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    desc = graph.descendants_of_indexes([0], sort=True)
    assert desc == [ops[1], ops[2]]

def test_nodes_between_s0_16():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    between = graph.nodes_between(ops[0], ops[2])
    assert ops[1] in between
    assert ops[0] in between
    assert ops[2] in between

def test_has_path_idx_s0_17():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    assert graph.has_path_idx(0, 2) is True
    assert graph.has_path_idx(2, 0) is False
    assert graph.has_path_idx(1, 1) is True

def test_has_path_s0_18():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    assert graph.has_path(ops[0], ops[2]) is True
    assert graph.has_path(ops[2], ops[0]) is False
    assert graph.has_path(ops[1], ops[1]) is True

def test_has_path_rejects_repeated_operator_s0_19():
    op = qml.Hadamard(0)
    ops = [op, op]
    graph = _make_graph(ops, wires=Wires([0]))
    with pytest.raises(ValueError, match='repeated'):
        graph.has_path(op, qml.PauliX(0))

def test_get_depth_simple_circuit_s0_20():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    assert graph.get_depth() == 3

def test_get_depth_empty_circuit_s0_21():
    graph = _make_graph([], wires=Wires([0]))
    assert graph.get_depth() == 0

def test_get_depth_parallel_ops_s0_22():
    ops = [qml.Hadamard(0), qml.Hadamard(1)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    assert graph.get_depth() == 1

def test_update_node_replaces_operator_s0_23():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1])]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    new_op = qml.PauliX(0)
    graph.update_node(ops[0], new_op)
    assert graph.operations[0] is new_op
    assert graph.operations[0].name == 'PauliX'

def test_update_node_wire_mismatch_raises_s0_24():
    ops = [qml.Hadamard(0)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    new_op = qml.Hadamard(1)
    with pytest.raises(ValueError, match='same wires'):
        graph.update_node(ops[0], new_op)

def test_parametrized_layers_s0_25():
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=1), qml.CNOT([0, 1])]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[1], 'op_idx': 1}]
    graph = _make_graph(ops, wires=Wires([0, 1]), par_info=par_info, trainable_params={0, 1})
    layers = graph.parametrized_layers
    assert len(layers) == 1
    assert isinstance(layers[0], Layer)
    assert layers[0].ops == [ops[0], ops[1]]
    assert layers[0].param_inds == [0, 1]
    assert layers[0].ops_inds == [0, 1]

def test_parametrized_layers_sequential_s0_26():
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[1], 'op_idx': 1}]
    graph = _make_graph(ops, wires=Wires([0]), par_info=par_info, trainable_params={0, 1})
    layers = graph.parametrized_layers
    assert len(layers) == 2
    assert layers[0].ops == [ops[0]]
    assert layers[1].ops == [ops[1]]

def test_iterate_parametrized_layers_s0_27():
    ops = [qml.RX(0.1, wires=0), qml.CNOT([0, 1]), qml.RY(0.2, wires=1)]
    par_info = [{'op': ops[0], 'op_idx': 0}, {'op': ops[2], 'op_idx': 2}]
    graph = _make_graph(ops, wires=Wires([0, 1]), par_info=par_info, trainable_params={0, 1})
    layer_data = list(graph.iterate_parametrized_layers())
    assert len(layer_data) == 2
    for ld in layer_data:
        assert isinstance(ld, LayerData)
        assert isinstance(ld.param_inds, tuple)

def test_max_simultaneous_measurements_s0_28():
    ops = [qml.Hadamard(0), qml.Hadamard(1)]
    obs = [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(1))]
    graph = _make_graph(ops, obs, wires=Wires([0, 1]))
    assert graph.max_simultaneous_measurements == 2

def test_max_simultaneous_measurements_empty_s0_29():
    graph = _make_graph([], wires=Wires([0]))
    assert graph.max_simultaneous_measurements == 1

def test_graph_edges_follow_wire_order_s0_30():
    ops = [qml.Hadamard(0), qml.CNOT([0, 1]), qml.PauliX(1)]
    graph = _make_graph(ops, wires=Wires([0, 1]))
    g = graph.graph
    assert g.num_nodes() == 3
    assert g.has_edge(0, 1)
    assert g.has_edge(1, 2)
    assert not g.has_edge(0, 2)

# === Segment 1 ===
import pytest
import numpy as np
import rustworkx as rx
import pennylane as qml
from pennylane.circuit_graph import CircuitGraph, Layer, LayerData, _get_wires
from pennylane.wires import Wires
from pennylane.queuing import WrappedObj

def _make_simple_graph():
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=1), qml.CNOT(wires=[0, 1])]
    obs = [qml.expval(qml.PauliZ(0))]
    return CircuitGraph(ops, obs, Wires([0, 1]))

def test_get_wires_returns_all_wires_when_obj_has_no_wires_s1_1():
    all_wires = Wires([0, 1, 2])
    op = qml.Identity(wires=[])
    assert _get_wires(op, all_wires) == all_wires

def test_get_wires_returns_obj_wires_when_present_s1_2():
    all_wires = Wires([0, 1, 2])
    op = qml.RX(0.1, wires=1)
    assert _get_wires(op, all_wires) == Wires([1])

def test_init_sets_basic_attributes_s1_3():
    ops = [qml.RX(0.1, wires=0)]
    obs = [qml.expval(qml.PauliZ(0))]
    cg = CircuitGraph(ops, obs, Wires([0]))
    assert cg.operations == ops
    assert cg.observables == obs
    assert cg.wires == Wires([0])
    assert cg.num_wires == 1
    assert cg.par_info is None
    assert cg.trainable_params is None

def test_init_with_par_info_and_trainable_params_s1_4():
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0, 'p_idx': 0}, {'op': ops[1], 'op_idx': 1, 'p_idx': 0}]
    cg = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params={0, 1})
    assert cg.par_info == par_info
    assert cg.trainable_params == {0, 1}

def test_str_representation_contains_sections_s1_5():
    cg = _make_simple_graph()
    s = str(cg)
    assert 'Operations' in s
    assert 'Observables' in s
    assert 'RX' in s
    assert 'expval' in s

def test_serialize_contains_delimiter_and_separator_s1_6():
    cg = _make_simple_graph()
    serialized = cg.serialize()
    assert '|||' in serialized
    assert '!' in serialized
    assert 'RX' in serialized
    assert 'CNOT' in serialized

def test_serialize_identity_observable_uses_identity_name_s1_7():
    ops = [qml.RX(0.1, wires=0)]
    obs = [qml.expval(qml.Identity(0))]
    cg = CircuitGraph(ops, obs, Wires([0]))
    serialized = cg.serialize()
    assert 'Identity' in serialized

def test_hash_is_consistent_with_serialize_s1_8():
    cg = _make_simple_graph()
    assert cg.hash == hash(cg.serialize())

def test_graph_property_returns_pydigraph_s1_9():
    cg = _make_simple_graph()
    assert isinstance(cg.graph, rx.PyDiGraph)

def test_wire_indices_returns_nodes_on_wire_s1_10():
    cg = _make_simple_graph()
    indices = cg.wire_indices(0)
    assert len(indices) == 3

def test_ancestors_raises_for_single_operator_s1_11():
    cg = _make_simple_graph()
    op = cg.operations[0]
    with pytest.raises(ValueError, match='accepts an iterable'):
        cg.ancestors(op)

def test_ancestors_raises_for_repeated_operator_s1_12():
    op = qml.RX(0.1, wires=0)
    ops = [op, op]
    cg = CircuitGraph(ops, [], Wires([0]))
    with pytest.raises(ValueError, match='occurs multiple times'):
        cg.ancestors([op])

def test_ancestors_returns_expected_ops_s1_13():
    cg = _make_simple_graph()
    cnot = cg.operations[2]
    anc = cg.ancestors([cnot])
    assert cg.operations[0] in anc
    assert cg.operations[1] in anc

def test_ancestors_sort_flag_s1_14():
    cg = _make_simple_graph()
    cnot = cg.operations[2]
    anc_sorted = cg.ancestors([cnot], sort=True)
    anc_unsorted = cg.ancestors([cnot], sort=False)
    assert set(map(id, anc_sorted)) == set(map(id, anc_unsorted))

def test_ancestors_of_indexes_returns_ops_s1_15():
    cg = _make_simple_graph()
    anc = cg.ancestors_of_indexes([2])
    assert cg.operations[0] in anc
    assert cg.operations[1] in anc

def test_descendants_raises_for_single_operator_s1_16():
    cg = _make_simple_graph()
    op = cg.operations[0]
    with pytest.raises(ValueError, match='accepts an iterable'):
        cg.descendants(op)

def test_descendants_raises_for_repeated_operator_s1_17():
    op = qml.RX(0.1, wires=0)
    ops = [op, op]
    cg = CircuitGraph(ops, [], Wires([0]))
    with pytest.raises(ValueError, match='occurs multiple times'):
        cg.descendants([op])

def test_descendants_returns_expected_ops_s1_18():
    cg = _make_simple_graph()
    rx_op = cg.operations[0]
    desc = cg.descendants([rx_op])
    assert cg.operations[2] in desc

def test_descendants_of_indexes_returns_ops_s1_19():
    cg = _make_simple_graph()
    desc = cg.descendants_of_indexes([0])
    assert cg.operations[2] in desc

def test_nodes_between_returns_path_nodes_s1_20():
    cg = _make_simple_graph()
    a = cg.operations[0]
    b = cg.operations[2]
    between = cg.nodes_between(a, b)
    assert a in between
    assert b in between

def test_parametrized_layers_empty_when_no_par_info_s1_21():
    cg2 = CircuitGraph([qml.RX(0.1, wires=0)], [], Wires([0]), par_info=[])
    layers = cg2.parametrized_layers
    assert len(layers) == 1
    assert layers[0].ops == []

def test_parametrized_layers_groups_ops_s1_22():
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=1)]
    par_info = [{'op': ops[0], 'op_idx': 0, 'p_idx': 0}, {'op': ops[1], 'op_idx': 1, 'p_idx': 0}]
    cg = CircuitGraph(ops, [], Wires([0, 1]), par_info=par_info, trainable_params={0, 1})
    layers = cg.parametrized_layers
    assert len(layers) == 1
    assert len(layers[0].ops) == 2

def test_parametrized_layers_splits_on_dependency_s1_23():
    ops = [qml.RX(0.1, wires=0), qml.RY(0.2, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0, 'p_idx': 0}, {'op': ops[1], 'op_idx': 1, 'p_idx': 0}]
    cg = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params={0, 1})
    layers = cg.parametrized_layers
    assert len(layers) == 2

def test_iterate_parametrized_layers_yields_layerdata_s1_24():
    ops = [qml.RX(0.1, wires=0)]
    par_info = [{'op': ops[0], 'op_idx': 0, 'p_idx': 0}]
    cg = CircuitGraph(ops, [], Wires([0]), par_info=par_info, trainable_params={0})
    results = list(cg.iterate_parametrized_layers())
    assert len(results) == 1
    assert isinstance(results[0], LayerData)
    assert results[0].ops == [ops[0]]
    assert results[0].param_inds == (0,)

def test_update_node_replaces_operator_s1_25():
    cg = _make_simple_graph()
    old = cg.operations[0]
    new = qml.RX(0.5, wires=0)
    cg.update_node(old, new)
    assert cg.operations[0] is new
    assert cg._queue[0] is new

def test_update_node_raises_on_wire_mismatch_s1_26():
    cg = _make_simple_graph()
    old = cg.operations[0]
    new = qml.RX(0.5, wires=1)
    with pytest.raises(ValueError, match='same wires'):
        cg.update_node(old, new)

def test_get_depth_empty_circuit_returns_zero_s1_27():
    cg = CircuitGraph([], [], Wires([0]))
    assert cg.get_depth() == 0

def test_get_depth_simple_circuit_s1_28():
    cg = _make_simple_graph()
    assert cg.get_depth() == 2

def test_has_path_idx_same_index_returns_true_s1_29():
    cg = _make_simple_graph()
    assert cg.has_path_idx(0, 0) is True

def test_has_path_idx_connected_s1_30():
    cg = _make_simple_graph()
    assert cg.has_path_idx(0, 2) is True

def test_has_path_idx_not_connected_s1_31():
    cg = _make_simple_graph()
    assert cg.has_path_idx(2, 0) is False

def test_has_path_same_object_returns_true_s1_32():
    cg = _make_simple_graph()
    op = cg.operations[0]
    assert cg.has_path(op, op) is True

def test_has_path_raises_for_repeated_operator_s1_33():
    op = qml.RX(0.1, wires=0)
    other = qml.RY(0.2, wires=0)
    cg = CircuitGraph([op, op, other], [], Wires([0]))
    with pytest.raises(ValueError, match='repeated'):
        cg.has_path(op, other)

def test_has_path_connected_s1_34():
    cg = _make_simple_graph()
    assert cg.has_path(cg.operations[0], cg.operations[2]) is True

def test_has_path_not_connected_s1_35():
    cg = _make_simple_graph()
    assert cg.has_path(cg.operations[2], cg.operations[0]) is False

def test_max_simultaneous_measurements_single_s1_36():
    cg = _make_simple_graph()
    assert cg.max_simultaneous_measurements == 1

def test_max_simultaneous_measurements_multiple_on_same_wire_s1_37():
    ops = [qml.RX(0.1, wires=0)]
    obs = [qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliX(0))]
    cg = CircuitGraph(ops, obs, Wires([0]))
    assert cg.max_simultaneous_measurements == 2

def test_max_simultaneous_measurements_no_observables_returns_one_s1_38():
    cg = CircuitGraph([qml.RX(0.1, wires=0)], [], Wires([0]))
    assert cg.max_simultaneous_measurements == 1

def test_layer_namedtuple_fields_s1_39():
    layer = Layer([], [], [])
    assert layer.ops == []
    assert layer.param_inds == []
    assert layer.ops_inds == []

def test_layerdata_namedtuple_fields_s1_40():
    ld = LayerData([], [], (), [])
    assert ld.pre_ops == []
    assert ld.ops == []
    assert ld.param_inds == ()
    assert ld.post_ops == []

def test_conditional_creates_edge_from_mid_measure_s1_41():
    with qml.queuing.AnnotatedQueue() as q:
        m = qml.measure(0)
        qml.cond(m, qml.PauliX)(wires=1)
    ops = list(q.queue)
    cg = CircuitGraph(ops, [], Wires([0, 1]))
    assert cg.graph.num_edges() >= 1

def test_ancestors_of_indexes_sort_flag_s1_42():
    cg = _make_simple_graph()
    anc_sorted = cg.ancestors_of_indexes([2], sort=True)
    anc_unsorted = cg.ancestors_of_indexes([2], sort=False)
    assert set(map(id, anc_sorted)) == set(map(id, anc_unsorted))

def test_descendants_of_indexes_sort_flag_s1_43():
    cg = _make_simple_graph()
    desc_sorted = cg.descendants_of_indexes([0], sort=True)
    desc_unsorted = cg.descendants_of_indexes([0], sort=False)
    assert set(map(id, desc_sorted)) == set(map(id, desc_unsorted))
