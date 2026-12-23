# === Segment 0 ===
import warnings
import pytest
import rustworkx as rx
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _DecompositionNode, _OperatorNode, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, null_decomp
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def _make_rule(name, resources, work_wire_spec=None, applicable=True):
    """Build a simple DecompositionRule for testing."""

    def _compute_resources(*args, **kwargs):
        return resources

    def _is_applicable(*args, **kwargs):
        return applicable

    def _get_work_wire_spec(*args, **kwargs):
        return work_wire_spec or WorkWireSpec()
    return DecompositionRule(_compute_resources, name=name, is_applicable=_is_applicable, get_work_wire_spec=_get_work_wire_spec)

def _rx_rep():
    return resource_rep(qml.RX, phi=0.5)

def _ry_rep():
    return resource_rep(qml.RY, phi=0.5)

def _rz_rep():
    return resource_rep(qml.RZ, phi=0.5)

def test_to_name_from_type_s0_1_s0_1_s0_1():
    assert _to_name(qml.RX) == 'RX'

def test_to_name_from_string_s0_2_s0_2_s0_2():
    assert _to_name('RX') == 'RX'

def test_to_name_translates_alias_s0_3_s0_3_s0_3():
    result = _to_name('CNOT')
    assert isinstance(result, str)

def test_graph_init_with_set_gate_set_s0_4_s0_4_s0_4():
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    assert graph._gate_set_weights == {'RX': 1.0}

def test_graph_init_with_dict_gate_set_s0_5_s0_5_s0_5():
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX: 2.5})
    assert graph._gate_set_weights == {'RX': 2.5}

def test_graph_init_with_string_gate_set_s0_6_s0_6_s0_6():
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={'RX'})
    assert graph._gate_set_weights == {'RX': 1.0}

def test_graph_has_start_node_s0_7_s0_7_s0_7():
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    assert graph._graph[graph._start] is None

def test_solve_returns_solution_s0_8_s0_8_s0_8():
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    solution = graph.solve()
    assert isinstance(solution, DecompGraphSolution)

def test_solve_warns_on_unsolved_op_s0_9_s0_9_s0_9():
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RY})
    with pytest.warns(UserWarning, match='unable to find a decomposition'):
        graph.solve()

def test_solution_is_solved_for_unsolved_op_s0_10_s0_10_s0_10():
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RY})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        solution = graph.solve()
    assert not solution.is_solved_for(qml.RX(0.5, wires=0))

def test_solution_is_solved_for_unknown_op_s0_11_s0_11_s0_11():
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RX})
    solution = graph.solve()
    assert not solution.is_solved_for(qml.RY(0.5, wires=0))

def test_solution_resource_estimate_unsolved_raises_s0_12_s0_12_s0_12():
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RY})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        solution = graph.solve()
    with pytest.raises(DecompositionError):
        solution.resource_estimate(qml.RX(0.5, wires=0))

def test_solution_decomposition_unsolved_raises_s0_13_s0_13_s0_13():
    graph = DecompositionGraph([qml.RX(0.5, wires=0)], gate_set={qml.RY})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        solution = graph.solve()
    with pytest.raises(DecompositionError):
        solution.decomposition(qml.RX(0.5, wires=0))

def test_visitor_init_s0_14_s0_14_s0_14():
    graph = rx.PyDiGraph()
    start = graph.add_node(None)
    visitor = DecompositionSearchVisitor(graph, {'RX': 1.0}, {start}, num_available_work_wires=0, lazy=True)
    assert visitor._graph is graph
    assert visitor._lazy is True
    assert visitor.num_available_work_wires == 0
    assert visitor.unsolved_op_indices == {start}
    assert visitor.distances == {}
    assert visitor.predecessors == {}

def test_visitor_edge_weight_float_s0_15_s0_15_s0_15():
    graph = rx.PyDiGraph()
    visitor = DecompositionSearchVisitor(graph, {}, set())
    assert visitor.edge_weight(2.5) == 2.5

def test_visitor_edge_weight_tuple_s0_16_s0_16_s0_16():
    graph = rx.PyDiGraph()
    op_idx = graph.add_node(None)
    d_idx = graph.add_node(None)
    visitor = DecompositionSearchVisitor(graph, {}, set())
    visitor.distances[op_idx] = Resources(weighted_cost=1.0)
    visitor.distances[d_idx] = Resources(weighted_cost=3.5)
    assert visitor.edge_weight((op_idx, d_idx)) == pytest.approx(2.5)

def test_visitor_discover_vertex_discards_unsolved_s0_17_s0_17_s0_17():
    graph = rx.PyDiGraph()
    start = graph.add_node(None)
    visitor = DecompositionSearchVisitor(graph, {}, {start}, lazy=False)
    visitor.discover_vertex(start, 0)
    assert start not in visitor.unsolved_op_indices

def test_visitor_discover_vertex_stops_when_lazy_and_all_solved_s0_18_s0_18_s0_18():
    graph = rx.PyDiGraph()
    start = graph.add_node(None)
    visitor = DecompositionSearchVisitor(graph, {}, {start}, lazy=True)
    with pytest.raises(Exception):
        visitor.discover_vertex(start, 0)

def test_graph_empty_operations_s0_19_s0_19_s0_19():
    graph = DecompositionGraph([], gate_set={qml.RX})
    solution = graph.solve()
    assert isinstance(solution, DecompGraphSolution)
import warnings
from unittest.mock import MagicMock
import pytest
import rustworkx as rx
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _DecompositionNode, _OperatorNode, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, null_decomp
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def _make_work_wire_spec(total=0):
    """Create a WorkWireSpec with the given total work wires."""
    return WorkWireSpec(work_wire_spec=total)

def test_to_name_with_type_s1_1_s0_20_s0_20():
    assert _to_name(qml.Hadamard) == 'Hadamard'

def test_to_name_with_compressed_resource_op_s1_2_s0_21_s0_21():
    rep = resource_rep(qml.Hadamard)
    assert _to_name(rep) == 'Hadamard'

def test_to_name_with_string_alias_s1_3_s0_22_s0_22():
    assert _to_name('Hadamard') == 'Hadamard'

def test_to_name_with_unknown_string_returns_string_s1_4_s0_23_s0_23():
    result = _to_name('ThisIsNotARealOpAliasXYZ')
    assert isinstance(result, str)

def test_operator_node_hash_ignores_work_wires_when_not_dependent_s1_5_s0_24_s0_24():
    rep = resource_rep(qml.Hadamard)
    n1 = _OperatorNode(rep, 0, work_wire_dependent=False)
    n2 = _OperatorNode(rep, 5, work_wire_dependent=False)
    assert hash(n1) == hash(n2)
    assert n1 == n2

def test_operator_node_hash_includes_work_wires_when_dependent_s1_6_s0_25_s0_25():
    rep = resource_rep(qml.Hadamard)
    n1 = _OperatorNode(rep, 0, work_wire_dependent=True)
    n2 = _OperatorNode(rep, 1, work_wire_dependent=True)
    assert hash(n1) != hash(n2)
    assert n1 != n2

def test_operator_node_eq_with_non_operator_node_s1_7_s0_26_s0_26():
    rep = resource_rep(qml.Hadamard)
    n = _OperatorNode(rep, 0)
    assert n != 'not a node'
    assert n != 42

def test_graph_with_empty_operations_list_s1_8_s0_27_s0_27():
    graph = DecompositionGraph([], gate_set={qml.Hadamard})
    assert graph._original_ops_indices == set()
    assert graph._start is not None

def test_graph_with_compressed_resource_op_input_s1_9_s0_28_s0_28():
    rep = resource_rep(qml.Hadamard)
    graph = DecompositionGraph([rep], gate_set={qml.Hadamard})
    assert len(graph._original_ops_indices) == 1

def test_add_decomp_skips_inapplicable_rule_s1_10_s0_29_s0_29():
    graph = DecompositionGraph([], gate_set={qml.Hadamard})
    rule = MagicMock(spec=DecompositionRule)
    rule.is_applicable.return_value = False
    rep = resource_rep(qml.Hadamard)
    op_node = _OperatorNode(rep, 0)
    op_idx = graph._graph.add_node(op_node)
    result = graph._add_decomp(rule, op_node, op_idx, 0)
    assert result is None

def test_get_pow_decompositions_z_zero_returns_null_decomp_s1_11_s0_30_s0_30():
    rep = resource_rep(qml.ops.Pow, base_class=qml.Hadamard, base_params={}, z=0)
    rules = DecompositionGraph._get_pow_decompositions(rep)
    assert rules == [null_decomp]

def test_get_pow_decompositions_z_one_returns_decompose_to_base_s1_12_s0_31_s0_31():
    from pennylane.decomposition.symbolic_decomposition import decompose_to_base
    rep = resource_rep(qml.ops.Pow, base_class=qml.Hadamard, base_params={}, z=1)
    rules = DecompositionGraph._get_pow_decompositions(rep)
    assert rules == [decompose_to_base]

def test_get_pow_decompositions_default_returns_repeat_pow_base_s1_13_s0_32_s0_32():
    from pennylane.decomposition.symbolic_decomposition import repeat_pow_base
    rep = resource_rep(qml.ops.Pow, base_class=qml.Hadamard, base_params={}, z=3)
    rules = DecompositionGraph._get_pow_decompositions(rep)
    assert rules == [repeat_pow_base]

def test_get_controlled_decompositions_global_phase_returns_empty_s1_14_s0_33_s0_33():
    graph = DecompositionGraph([], gate_set={qml.Hadamard})
    rep = resource_rep(qml.ops.Controlled, base_class=qml.GlobalPhase, base_params={}, num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
    rules = graph._get_controlled_decompositions(rep)
    assert rules == []

def test_solve_warns_on_unsolved_ops_s1_15_s0_34_s0_34():
    graph = DecompositionGraph([qml.QFT(wires=[0, 1])], gate_set={qml.Hadamard})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        graph.solve()
    assert any(('unable to find a decomposition' in str(warning.message) for warning in w))

def test_visitor_edge_weight_non_tuple_returns_float_s1_16_s0_35_s0_35():
    graph = rx.PyDiGraph()
    visitor = DecompositionSearchVisitor(graph, {}, set())
    assert visitor.edge_weight(3.5) == 3.5
    assert visitor.edge_weight(0) == 0.0

def test_visitor_edge_weight_tuple_computes_difference_s1_17_s0_36_s0_36():
    graph = rx.PyDiGraph()
    visitor = DecompositionSearchVisitor(graph, {}, set())
    visitor.distances[0] = Resources(weighted_cost=10.0)
    visitor.distances[1] = Resources(weighted_cost=15.0)
    assert visitor.edge_weight((0, 1)) == 5.0

def test_visitor_discover_vertex_discards_from_unsolved_s1_18_s0_37_s0_37():
    graph = rx.PyDiGraph()
    visitor = DecompositionSearchVisitor(graph, {}, {0, 1, 2}, lazy=False)
    visitor.discover_vertex(0, 0)
    assert 0 not in visitor.unsolved_op_indices
    assert visitor.unsolved_op_indices == {1, 2}

def test_visitor_discover_vertex_stops_search_when_lazy_and_all_solved_s1_19_s0_38_s0_38():
    from rustworkx.visit import StopSearch
    graph = rx.PyDiGraph()
    visitor = DecompositionSearchVisitor(graph, {}, {0}, lazy=True)
    with pytest.raises(StopSearch):
        visitor.discover_vertex(0, 0)

def test_visitor_discover_vertex_no_stop_when_not_lazy_s1_20_s0_39_s0_39():
    graph = rx.PyDiGraph()
    visitor = DecompositionSearchVisitor(graph, {}, {0}, lazy=False)
    visitor.discover_vertex(0, 0)
    assert visitor.unsolved_op_indices == set()

def test_visitor_examine_edge_ignores_operator_target_s1_21_s0_40_s0_40():
    graph = rx.PyDiGraph()
    op_node = _OperatorNode(resource_rep(qml.Hadamard), 0)
    src_idx = graph.add_node(None)
    tgt_idx = graph.add_node(op_node)
    visitor = DecompositionSearchVisitor(graph, {}, set())
    visitor.examine_edge((src_idx, tgt_idx, None))

def test_visitor_edge_relaxed_from_start_to_operator_s1_22_s0_41_s0_41():
    graph = rx.PyDiGraph()
    rep = resource_rep(qml.Hadamard)
    op_node = _OperatorNode(rep, 0)
    src_idx = graph.add_node(None)
    tgt_idx = graph.add_node(op_node)
    visitor = DecompositionSearchVisitor(graph, {'Hadamard': 2.0}, set())
    visitor.edge_relaxed((src_idx, tgt_idx, None))
    assert visitor.distances[tgt_idx].weighted_cost == 2.0
    assert visitor.num_work_wires_used[tgt_idx] == 0

def test_init_fixed_and_alt_decomps_not_swapped_s1_1_s0_42():
    from pennylane.decomposition.decomposition_graph import DecompositionGraph
    import pennylane as qml

    def fixed_rule(*args, **kwargs):
        return []

    def alt_rule(*args, **kwargs):
        return []
    graph = DecompositionGraph(operations=[], gate_set={qml.Hadamard}, fixed_decomps={qml.Hadamard: fixed_rule}, alt_decomps={qml.Hadamard: alt_rule})
    assert graph._fixed_decomps['Hadamard'] is fixed_rule
    assert graph._alt_decomps['Hadamard'] is alt_rule

# === Segment 1 ===
def test_decomposition_uses_predecessor_not_successor_s1_1():
    import pennylane as qml
    from pennylane.decomposition.decomposition_graph import DecompositionGraph

    def rule(*args, **kwargs):
        return []
    graph = DecompositionGraph(operations=[qml.CRY(0.2, wires=[0, 2])], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    result = solution.decomposition(qml.CRY(0.2, wires=[0, 2]))
    assert result is not None
    assert callable(result)
