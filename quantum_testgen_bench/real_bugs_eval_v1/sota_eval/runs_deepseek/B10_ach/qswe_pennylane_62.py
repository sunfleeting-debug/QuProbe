# === Segment 0 ===
import warnings
import pytest
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _OperatorNode, _DecompositionNode
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, null_decomp
from pennylane.exceptions import DecompositionError

def _make_rule(num_work_wires=0, produces=None):
    """Helper to build a simple DecompositionRule for testing."""
    produces = produces or {}

    def _compute_resources(*args, **kwargs):
        return Resources(produces)

    def _is_applicable(*args, **kwargs):
        return True

    def _get_work_wire_spec(*args, **kwargs):
        return WorkWireSpec(num_work_wires, num_work_wires)
    return DecompositionRule(_compute_resources, _is_applicable, _get_work_wire_spec)

def _rx_rep():
    return resource_rep(qml.RX, **qml.RX(0.5, wires=0).resource_params)

def _ry_rep():
    return resource_rep(qml.RY, **qml.RY(0.5, wires=0).resource_params)

def test_operator_node_hash_and_eq_s0_1_s0_1_s0_1_s0_1():
    """_OperatorNode hashes by op when not work-wire dependent, and by (op, count) otherwise."""
    op = _rx_rep()
    n1 = _OperatorNode(op, 0, False)
    n2 = _OperatorNode(op, 3, False)
    assert hash(n1) == hash(n2)
    assert n1 == n2
    n3 = _OperatorNode(op, 0, True)
    n4 = _OperatorNode(op, 1, True)
    assert hash(n3) != hash(n4)
    assert n3 != n4
    assert n3 == _OperatorNode(op, 0, True)

def test_operator_node_eq_non_node_s0_2_s0_2_s0_2_s0_2():
    """_OperatorNode.__eq__ returns False for non-_OperatorNode objects."""
    op = _rx_rep()
    node = _OperatorNode(op, 0, False)
    assert node != 'not a node'
    assert node != 42

def test_graph_init_with_set_gate_set_s0_3_s0_3_s0_3_s0_3():
    """DecompositionGraph initializes with a set gate set and assigns weight 1.0."""
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    assert graph._gate_set_weights == {'RX': 1.0}
    assert len(graph._original_ops_indices) == 1

def test_graph_init_with_dict_gate_set_s0_4_s0_4_s0_4_s0_4():
    """DecompositionGraph initializes with a dict gate set and preserves weights."""
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX: 2.5, qml.RY: 1.0})
    assert graph._gate_set_weights == {'RX': 2.5, 'RY': 1.0}

def test_graph_init_with_string_gate_set_s0_5_s0_5_s0_5_s0_5():
    """DecompositionGraph accepts string gate names in the gate set."""
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={'RX'})
    assert 'RX' in graph._gate_set_weights

def test_graph_init_with_compressed_resource_op_s0_6_s0_6_s0_6_s0_6():
    """DecompositionGraph accepts CompressedResourceOp inputs."""
    op = _rx_rep()
    graph = DecompositionGraph([op], gate_set={qml.RX})
    assert len(graph._original_ops_indices) == 1

def test_graph_has_start_node_s0_7_s0_7_s0_7_s0_7():
    """The graph contains a start node at index 0."""
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    assert graph._start == 0
    assert graph._graph[graph._start] is None

def test_solve_unsolved_op_warns_s0_8_s0_8_s0_8_s0_8():
    """Solving with an op that cannot be decomposed emits a UserWarning."""
    graph = DecompositionGraph([qml.RY(0.5, wires=0)], gate_set={qml.RX})
    with pytest.warns(UserWarning, match='unable to find a decomposition'):
        solution = graph.solve()
    assert not solution.is_solved_for(qml.RY(0.5, wires=0))

def test_solution_is_solved_for_unknown_op_s0_9_s0_9_s0_9_s0_9():
    """is_solved_for returns False for an op not present in the graph."""
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    solution = graph.solve()
    assert not solution.is_solved_for(qml.RY(0.5, wires=0))

def test_solution_resource_estimate_raises_for_unsolved_s0_10_s0_10_s0_10_s0_10():
    """resource_estimate raises DecompositionError for an unsolved op."""
    graph = DecompositionGraph([qml.RY(0.5, wires=0)], gate_set={qml.RX})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        solution = graph.solve()
    with pytest.raises(DecompositionError):
        solution.resource_estimate(qml.RY(0.5, wires=0))

def test_solution_decomposition_raises_for_unsolved_s0_11_s0_11_s0_11_s0_11():
    """decomposition raises DecompositionError for an unsolved op."""
    graph = DecompositionGraph([qml.RY(0.5, wires=0)], gate_set={qml.RX})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        solution = graph.solve()
    with pytest.raises(DecompositionError):
        solution.decomposition(qml.RY(0.5, wires=0))

def test_search_visitor_initialization_s0_12_s0_12_s0_12_s0_12():
    """DecompositionSearchVisitor initializes its attributes correctly."""
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, num_available_work_wires=0, lazy=True)
    assert visitor.num_available_work_wires == 0
    assert visitor._lazy is True
    assert visitor.unsolved_op_indices == graph._original_ops_indices
    assert visitor.distances == {}
    assert visitor.predecessors == {}

def test_search_visitor_edge_weight_scalar_s0_13_s0_13_s0_13_s0_13():
    """edge_weight returns the float value for scalar edge objects."""
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices)
    assert visitor.edge_weight(2.5) == 2.5

def test_search_visitor_edge_weight_tuple_s0_14_s0_14_s0_14_s0_14():
    """edge_weight computes the difference of weighted costs for tuple edges."""
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices)
    visitor.distances[0] = Resources(weighted_cost=1.0)
    visitor.distances[1] = Resources(weighted_cost=4.0)
    assert visitor.edge_weight((0, 1)) == 3.0

def test_search_visitor_discover_vertex_discards_unsolved_s0_15_s0_15_s0_15_s0_15():
    """discover_vertex removes the vertex from unsolved_op_indices."""
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, lazy=False)
    idx = next(iter(graph._original_ops_indices))
    visitor.discover_vertex(idx, 0)
    assert idx not in visitor.unsolved_op_indices

def test_search_visitor_discover_vertex_stops_when_lazy_s0_16_s0_16_s0_16_s0_16():
    """discover_vertex raises StopSearch when all ops are solved and lazy is True."""
    from rustworkx.visit import StopSearch
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, lazy=True)
    idx = next(iter(graph._original_ops_indices))
    with pytest.raises(StopSearch):
        visitor.discover_vertex(idx, 0)

def test_solution_all_solutions_empty_for_unknown_op_s0_17_s0_17_s0_17_s0_17():
    """_all_solutions returns an empty iterable for an op not in the graph."""
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    solution = graph.solve()
    result = list(solution._all_solutions(solution._visitor, qml.RY(0.5, wires=0), 0))
    assert result == []

def test_graph_op_to_op_nodes_mapping_s0_18_s0_18_s0_18_s0_18():
    """_op_to_op_nodes maps each op rep to its set of operator nodes."""
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    rx_rep = _rx_rep()
    assert rx_rep in graph._op_to_op_nodes
    assert len(graph._op_to_op_nodes[rx_rep]) >= 1

def test_graph_all_op_indices_contains_original_s0_19_s0_19_s0_19_s0_19():
    """_all_op_indices contains entries for all original op nodes."""
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    assert len(graph._all_op_indices) >= 1
    for idx in graph._original_ops_indices:
        assert idx in graph._all_op_indices.values()
import warnings
import pytest
import rustworkx as rx
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _OperatorNode, _DecompositionNode, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, null_decomp
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def test_operator_node_hash_ignores_work_wire_when_not_dependent_s1_1_s0_20_s0_20_s0_20():
    op = resource_rep(qml.Hadamard)
    n1 = _OperatorNode(op, 0, work_wire_dependent=False)
    n2 = _OperatorNode(op, 5, work_wire_dependent=False)
    assert hash(n1) == hash(n2)

def test_operator_node_hash_includes_work_wire_when_dependent_s1_2_s0_21_s0_21_s0_21():
    op = resource_rep(qml.Hadamard)
    n1 = _OperatorNode(op, 0, work_wire_dependent=True)
    n2 = _OperatorNode(op, 1, work_wire_dependent=True)
    assert hash(n1) != hash(n2)

def test_operator_node_eq_returns_false_for_non_operator_node_s1_3_s0_22_s0_22_s0_22():
    op = resource_rep(qml.Hadamard)
    node = _OperatorNode(op, 0)
    assert node.__eq__('not a node') is False
    assert node.__eq__(42) is False

def test_operator_node_eq_compares_work_wire_when_dependent_s1_4_s0_23_s0_23_s0_23():
    op = resource_rep(qml.Hadamard)
    n1 = _OperatorNode(op, 0, work_wire_dependent=True)
    n2 = _OperatorNode(op, 0, work_wire_dependent=True)
    n3 = _OperatorNode(op, 1, work_wire_dependent=True)
    assert n1 == n2
    assert n1 != n3

def test_operator_node_eq_ignores_work_wire_when_not_dependent_s1_5_s0_24_s0_24_s0_24():
    op = resource_rep(qml.Hadamard)
    n1 = _OperatorNode(op, 0, work_wire_dependent=False)
    n2 = _OperatorNode(op, 3, work_wire_dependent=False)
    assert n1 == n2

def test_decomposition_node_count_returns_zero_for_missing_op_s1_6_s0_25_s0_25_s0_25():
    rule = null_decomp
    res = Resources({resource_rep(qml.Hadamard): 1})
    spec = WorkWireSpec(0, 0)
    node = _DecompositionNode(rule, res, spec, 0)
    assert node.count(resource_rep(qml.CNOT)) == 0

def test_decomposition_node_is_feasible_none_work_wires_always_true_s1_7_s0_26_s0_26_s0_26():
    rule = null_decomp
    res = Resources()
    spec = WorkWireSpec(10, 10)
    node = _DecompositionNode(rule, res, spec, 5)
    assert node.is_feasible(None) is True

def test_decomposition_node_is_feasible_boundary_s1_8_s0_27_s0_27_s0_27():
    rule = null_decomp
    res = Resources()
    spec = WorkWireSpec(2, 2)
    node = _DecompositionNode(rule, res, spec, 3)
    assert node.is_feasible(7) is True
    assert node.is_feasible(6) is False

def test_to_name_with_type_s1_9_s0_28_s0_28_s0_28():
    assert _to_name(qml.Hadamard) == 'Hadamard'

def test_to_name_with_compressed_resource_op_s1_10_s0_29_s0_29_s0_29():
    op = resource_rep(qml.CNOT)
    assert _to_name(op) == 'CNOT'

def test_to_name_with_string_alias_s1_11_s0_30_s0_30_s0_30():
    assert _to_name('Hadamard') == 'Hadamard'

def test_to_name_with_invalid_type_raises_s1_12_s0_31_s0_31_s0_31():
    with pytest.raises(AssertionError):
        _to_name(123)

def test_graph_with_empty_operations_list_s1_13_s0_32_s0_32_s0_32():
    graph = DecompositionGraph([], gate_set={qml.Hadamard})
    assert graph._original_ops_indices == set()
    assert graph._start == 0

def test_graph_with_compressed_resource_op_input_s1_14_s0_33_s0_33_s0_33():
    op = resource_rep(qml.Hadamard)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    assert len(graph._original_ops_indices) == 1

def test_graph_with_operator_instance_input_s1_15_s0_34_s0_34_s0_34():
    op = qml.RX(0.5, wires=0)
    graph = DecompositionGraph([op], gate_set={qml.RX})
    assert len(graph._original_ops_indices) == 1

def test_get_decompositions_adjoint_of_adjoint_returns_cancel_s1_16_s0_35_s0_35_s0_35():
    op = qml.adjoint(qml.adjoint(qml.Hadamard(0)))
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_decompositions(rep)
    from pennylane.decomposition.symbolic_decomposition import cancel_adjoint
    assert cancel_adjoint in decomps

def test_get_pow_decompositions_z_zero_returns_null_s1_17_s0_36_s0_36_s0_36():
    op = qml.pow(qml.Hadamard(0), 0)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_pow_decompositions(rep)
    assert decomps == [null_decomp]

def test_get_pow_decompositions_z_one_returns_decompose_to_base_s1_18_s0_37_s0_37_s0_37():
    from pennylane.decomposition.symbolic_decomposition import decompose_to_base
    op = qml.pow(qml.Hadamard(0), 1)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_pow_decompositions(rep)
    assert decomps == [decompose_to_base]

def test_get_pow_decompositions_nested_pow_returns_merge_s1_19_s0_38_s0_38_s0_38():
    from pennylane.decomposition.symbolic_decomposition import merge_powers
    op = qml.pow(qml.pow(qml.Hadamard(0), 2), 3)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_pow_decompositions(rep)
    assert decomps == [merge_powers]

def test_get_pow_decompositions_adjoint_base_returns_flip_s1_20_s0_39_s0_39_s0_39():
    from pennylane.decomposition.symbolic_decomposition import flip_pow_adjoint
    op = qml.pow(qml.adjoint(qml.Hadamard(0)), 2)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_pow_decompositions(rep)
    assert decomps == [flip_pow_adjoint]

def test_get_pow_decompositions_default_returns_repeat_s1_21_s0_40_s0_40_s0_40():
    from pennylane.decomposition.symbolic_decomposition import repeat_pow_base
    op = qml.pow(qml.Hadamard(0), 2)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_pow_decompositions(rep)
    assert decomps == [repeat_pow_base]

def test_get_controlled_decompositions_adjoint_base_returns_flip_s1_22_s0_41_s0_41_s0_41():
    from pennylane.decomposition.symbolic_decomposition import flip_control_adjoint
    op = qml.ctrl(qml.adjoint(qml.Hadamard(0)), control=1)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_controlled_decompositions(rep)
    assert decomps == [flip_control_adjoint]

def test_get_controlled_decompositions_global_phase_returns_empty_s1_23_s0_42_s0_42_s0_42():
    op = qml.ctrl(qml.GlobalPhase(0.5), control=1)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_controlled_decompositions(rep)
    assert decomps == []

def test_solve_warns_when_unsolved_s1_24_s0_43_s0_43_s0_43():
    graph = DecompositionGraph([qml.QFT(wires=[0, 1])], gate_set={qml.Hadamard})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        graph.solve()
    assert any(('unable to find a decomposition' in str(w.message) for w in caught))

def test_visitor_edge_weight_non_tuple_returns_float_s1_25_s0_44_s0_44_s0_44():
    graph = rx.PyDiGraph()
    visitor = DecompositionSearchVisitor(graph, {}, set())
    assert visitor.edge_weight(3) == 3.0
    assert visitor.edge_weight(0.5) == 0.5

def test_visitor_edge_weight_tuple_uses_distances_s1_26_s0_45_s0_45_s0_45():
    graph = rx.PyDiGraph()
    visitor = DecompositionSearchVisitor(graph, {}, set())
    visitor.distances[0] = Resources(weighted_cost=1.0)
    visitor.distances[1] = Resources(weighted_cost=4.0)
    assert visitor.edge_weight((0, 1)) == 3.0

def test_visitor_discover_vertex_discards_from_unsolved_s1_27_s0_46_s0_46_s0_46():
    graph = rx.PyDiGraph()
    visitor = DecompositionSearchVisitor(graph, {}, {0, 1}, lazy=False)
    visitor.discover_vertex(0, 0)
    assert 0 not in visitor.unsolved_op_indices
    assert 1 in visitor.unsolved_op_indices

def test_visitor_discover_vertex_raises_stop_when_lazy_and_all_solved_s1_28_s0_47_s0_47_s0_47():
    from rustworkx.visit import StopSearch
    graph = rx.PyDiGraph()
    visitor = DecompositionSearchVisitor(graph, {}, {0}, lazy=True)
    with pytest.raises(StopSearch):
        visitor.discover_vertex(0, 0)

def test_visitor_discover_vertex_no_stop_when_not_lazy_s1_29_s0_48_s0_48_s0_48():
    graph = rx.PyDiGraph()
    visitor = DecompositionSearchVisitor(graph, {}, {0}, lazy=False)
    visitor.discover_vertex(0, 0)
    assert visitor.unsolved_op_indices == set()

def test_visitor_examine_edge_ignores_operator_target_s1_30_s0_49_s0_49_s0_49():
    graph = rx.PyDiGraph()
    op_node = _OperatorNode(resource_rep(qml.Hadamard), 0)
    src = graph.add_node(None)
    tgt = graph.add_node(op_node)
    visitor = DecompositionSearchVisitor(graph, {}, set())
    visitor.examine_edge((src, tgt, 0))
    assert tgt not in visitor.distances

def test_visitor_examine_edge_initializes_distance_for_decomp_node_s1_31_s0_50_s0_50_s0_50():
    graph = rx.PyDiGraph()
    op_node = _OperatorNode(resource_rep(qml.Hadamard), 0)
    d_node = _DecompositionNode(null_decomp, Resources({resource_rep(qml.Hadamard): 1}), WorkWireSpec(0, 0), 0)
    src = graph.add_node(op_node)
    tgt = graph.add_node(d_node)
    visitor = DecompositionSearchVisitor(graph, {}, set())
    visitor.distances[src] = Resources({resource_rep(qml.Hadamard): 1}, 1.0)
    visitor.examine_edge((src, tgt, 0))
    assert tgt in visitor.distances

def test_visitor_examine_edge_prunes_infeasible_decomp_s1_32_s0_51_s0_51_s0_51():
    from rustworkx.visit import PruneSearch
    graph = rx.PyDiGraph()
    op_node = _OperatorNode(resource_rep(qml.Hadamard), 0)
    d_node = _DecompositionNode(null_decomp, Resources({resource_rep(qml.Hadamard): 1}), WorkWireSpec(5, 5), 0)
    src = graph.add_node(op_node)
    tgt = graph.add_node(d_node)
    visitor = DecompositionSearchVisitor(graph, {}, set(), num_available_work_wires=1)
    visitor.distances[src] = Resources({resource_rep(qml.Hadamard): 1}, 1.0)
    with pytest.raises(PruneSearch):
        visitor.examine_edge((src, tgt, 0))

def test_visitor_examine_edge_src_none_returns_early_s1_33_s0_52_s0_52_s0_52():
    graph = rx.PyDiGraph()
    d_node = _DecompositionNode(null_decomp, Resources(), WorkWireSpec(0, 0), 0)
    src = graph.add_node(None)
    tgt = graph.add_node(d_node)
    visitor = DecompositionSearchVisitor(graph, {}, set())
    visitor.examine_edge((src, tgt, 0))
    assert tgt in visitor.distances

def test_visitor_edge_relaxed_from_start_to_operator_s1_34_s0_53_s0_53_s0_53():
    graph = rx.PyDiGraph()
    op_node = _OperatorNode(resource_rep(qml.Hadamard), 0)
    src = graph.add_node(None)
    tgt = graph.add_node(op_node)
    visitor = DecompositionSearchVisitor(graph, {'Hadamard': 2.0}, set())
    visitor.edge_relaxed((src, tgt, 0))
    assert visitor.distances[tgt].weighted_cost == 2.0
    assert visitor.num_work_wires_used[tgt] == 0

def test_visitor_edge_relaxed_to_decomp_node_adds_work_wires_s1_35_s0_54_s0_54_s0_54():
    graph = rx.PyDiGraph()
    op_node = _OperatorNode(resource_rep(qml.Hadamard), 0)
    d_node = _DecompositionNode(null_decomp, Resources(), WorkWireSpec(3, 3), 0)
    src = graph.add_node(op_node)
    tgt = graph.add_node(d_node)
    visitor = DecompositionSearchVisitor(graph, {}, set())
    visitor.edge_relaxed((src, tgt, 0))
    assert visitor.num_work_wires_used[tgt] == 6

def test_visitor_edge_relaxed_to_operator_sets_predecessor_s1_36_s0_55_s0_55_s0_55():
    graph = rx.PyDiGraph()
    op_node = _OperatorNode(resource_rep(qml.Hadamard), 0)
    d_node = _DecompositionNode(null_decomp, Resources(), WorkWireSpec(0, 0), 0)
    src = graph.add_node(d_node)
    tgt = graph.add_node(op_node)
    visitor = DecompositionSearchVisitor(graph, {}, set())
    visitor.distances[src] = Resources({resource_rep(qml.Hadamard): 1}, 1.0)
    visitor.num_work_wires_used[src] = 2
    visitor.edge_relaxed((src, tgt, 0))
    assert visitor.predecessors[tgt] == src
    assert visitor.distances[tgt] == visitor.distances[src]
    assert visitor.num_work_wires_used[tgt] == 2

def test_work_wire_dependent_op_marked_in_set_s1_37_s0_56_s0_56_s0_56():
    op = qml.ctrl(qml.Hadamard(0), control=1)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard, qml.CNOT})
    assert graph._graph is not None

def test_fixed_and_alt_decomps_not_swapped_s1_1_s0_57_s0_57():
    from pennylane.decomposition.decomposition_graph import DecompositionGraph
    import pennylane as qml

    def fixed_rule(*args, **kwargs):
        return []

    def alt_rule(*args, **kwargs):
        return []
    graph = DecompositionGraph(operations=[qml.Hadamard(0)], gate_set={qml.Hadamard}, fixed_decomps={qml.Hadamard: fixed_rule}, alt_decomps={qml.Hadamard: alt_rule})
    assert graph._fixed_decomps['Hadamard'] is fixed_rule
    assert graph._alt_decomps['Hadamard'] is alt_rule

def test_decomposition_forwards_none_num_work_wires_s1_1_s0_58():
    import pennylane as qml
    from pennylane.decomposition.decomposition_graph import DecompositionGraph
    graph = DecompositionGraph(operations=[qml.Hadamard(0)], gate_set={qml.Hadamard})
    solution = graph.solve()
    captured = {}
    original = solution._get_best_solution

    def spy(visitor, op, num_work_wires):
        captured['num_work_wires'] = num_work_wires
        return original(visitor, op, num_work_wires)
    solution._get_best_solution = spy
    try:
        solution.decomposition(qml.Hadamard(0), num_work_wires=None)
    except Exception:
        pass
    assert captured['num_work_wires'] is None

# === Segment 1 ===
def test_decomp_graph_solution_attributes_not_swapped_s1_1():
    import pennylane as qml
    from pennylane.decomposition.decomposition_graph import DecompositionGraph
    graph = DecompositionGraph(operations=[qml.Hadamard(0)], gate_set={qml.Hadamard})
    solution = graph.solve()
    assert solution._op_to_op_nodes is not solution._all_op_indices
    assert isinstance(solution._all_op_indices, dict)
    assert isinstance(solution._op_to_op_nodes, dict)
    for key, value in solution._all_op_indices.items():
        assert isinstance(value, int)
    for key, value in solution._op_to_op_nodes.items():
        assert isinstance(value, set)
