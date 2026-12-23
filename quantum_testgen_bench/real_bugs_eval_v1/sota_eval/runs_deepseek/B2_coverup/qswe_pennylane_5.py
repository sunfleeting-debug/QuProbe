# === Segment 0 ===
import pytest
import rustworkx as rx
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompositionSearchVisitor, _OperatorNode, _DecompositionNode
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec
from pennylane.decomposition.resources import CompressedResourceOp, Resources

def _make_rule(name='dummy_rule'):

    def _impl(*args, **kwargs):
        pass
    _impl.__name__ = name
    return DecompositionRule(_impl, resources={qml.RX: 1})

def test_edge_relaxed_start_to_operator_node_s0_1():
    """Covers lines 766-770: src node is None (the start node) and target is an _OperatorNode."""
    graph = rx.PyDiGraph()
    start = graph.add_node(None)
    op = CompressedResourceOp(qml.RX)
    op_node = _OperatorNode(op, 0)
    op_idx = graph.add_node(op_node)
    graph.add_edge(start, op_idx, 1.0)
    gate_set = {'RX': 1.0}
    visitor = DecompositionSearchVisitor(graph, gate_set, {op_idx})
    visitor.edge_relaxed((start, op_idx, 1.0))
    assert op_idx in visitor.distances
    assert visitor.distances[op_idx].gate_counts == {op: 1}
    assert visitor.distances[op_idx].weighted_cost == 1.0
    assert visitor.num_work_wires_used[op_idx] == 0

def test_edge_relaxed_to_decomposition_node_s0_2():
    """Covers lines 771-772: target is a _DecompositionNode, work wires accumulate."""
    graph = rx.PyDiGraph()
    op = CompressedResourceOp(qml.RX)
    op_node = _OperatorNode(op, 0)
    op_idx = graph.add_node(op_node)
    rule = _make_rule()
    spec = WorkWireSpec(zeroed=1, borrowed=2, burnable=0, garbage=0)
    decomp_node = _DecompositionNode(rule=rule, decomp_resource=Resources({op: 1}, 1.0), work_wire_spec=spec, num_work_wire_not_available=0)
    decomp_idx = graph.add_node(decomp_node)
    graph.add_edge(op_idx, decomp_idx, 0.0)
    visitor = DecompositionSearchVisitor(graph, {'RX': 1.0}, {op_idx})
    visitor.num_work_wires_used[decomp_idx] = 1
    visitor.edge_relaxed((op_idx, decomp_idx, 0.0))
    assert visitor.num_work_wires_used[decomp_idx] == 1 + spec.total
    assert spec.total == 3

def test_edge_relaxed_to_operator_node_from_decomposition_s0_3():
    """Covers lines 773-776: target is an _OperatorNode and src is not None."""
    graph = rx.PyDiGraph()
    src_op = CompressedResourceOp(qml.RX)
    src_node = _OperatorNode(src_op, 0)
    src_idx = graph.add_node(src_node)
    target_op = CompressedResourceOp(qml.RY)
    target_node = _OperatorNode(target_op, 0)
    target_idx = graph.add_node(target_node)
    graph.add_edge(src_idx, target_idx, 0.0)
    visitor = DecompositionSearchVisitor(graph, {'RX': 1.0, 'RY': 1.0}, {src_idx})
    visitor.distances[src_idx] = Resources({src_op: 2}, 2.0)
    visitor.num_work_wires_used[src_idx] = 5
    visitor.edge_relaxed((src_idx, target_idx, 0.0))
    assert visitor.predecessors[target_idx] == src_idx
    assert visitor.distances[target_idx] is visitor.distances[src_idx]
    assert visitor.distances[target_idx].gate_counts == {src_op: 2}
    assert visitor.distances[target_idx].weighted_cost == 2.0
    assert visitor.num_work_wires_used[target_idx] == 5

def test_edge_relaxed_operator_node_with_non_none_src_but_not_decomp_s0_4():
    """Covers the elif branch for _OperatorNode when src is not None (line 773-776)."""
    graph = rx.PyDiGraph()
    src_op = CompressedResourceOp(qml.RX)
    src_node = _OperatorNode(src_op, 0)
    src_idx = graph.add_node(src_node)
    target_op = CompressedResourceOp(qml.RY)
    target_node = _OperatorNode(target_op, 0)
    target_idx = graph.add_node(target_node)
    visitor = DecompositionSearchVisitor(graph, {'RX': 1.0, 'RY': 1.0}, {src_idx})
    visitor.distances[src_idx] = Resources({src_op: 1}, 1.0)
    visitor.num_work_wires_used[src_idx] = 2
    visitor.edge_relaxed((src_idx, target_idx, 0.0))
    assert visitor.predecessors[target_idx] == src_idx
    assert visitor.distances[target_idx] is visitor.distances[src_idx]
    assert visitor.num_work_wires_used[target_idx] == 2

def test_edge_relaxed_via_full_dijkstra_search_s0_5():
    """Integration test: run a real Dijkstra search that exercises edge_relaxed branches."""
    op = qml.CRX(0.5, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    assert solution.is_solved_for(op)
    estimate = solution.resource_estimate(op)
    assert estimate.num_gates > 0

# === Segment 1 ===
import pytest
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph

def test_decomposition_graph_dict_gate_set_weights_s1_1():
    """Test that a dict gate_set is converted to gate weights (line 225)."""
    op = qml.CRX(0.5, wires=[0, 1])
    gate_set = {'RZ': 1.0, 'RX': 2.0, 'CNOT': 3.0, 'GlobalPhase': 0.5}
    graph = DecompositionGraph(operations=[op], gate_set=gate_set)
    assert graph._gate_set_weights == {'RZ': 1.0, 'RX': 2.0, 'CNOT': 3.0, 'GlobalPhase': 0.5}
    solution = graph.solve()
    assert solution.is_solved_for(op)
    resources = solution.resource_estimate(op)
    assert resources.weighted_cost > 0

def test_decomposition_graph_dict_gate_set_weights_with_type_keys_s1_2():
    """Test dict gate_set with operator type keys and string keys mixed."""
    op = qml.CRX(0.5, wires=[0, 1])
    gate_set = {qml.RZ: 1.0, 'RX': 2.0, qml.CNOT: 3.0, 'GlobalPhase': 0.5}
    graph = DecompositionGraph(operations=[op], gate_set=gate_set)
    assert graph._gate_set_weights == {'RZ': 1.0, 'RX': 2.0, 'CNOT': 3.0, 'GlobalPhase': 0.5}
    solution = graph.solve()
    assert solution.is_solved_for(op)

def test_decomposition_graph_dict_gate_set_weights_affects_cost_s1_3():
    """Test that custom weights in a dict gate_set change the weighted cost."""
    op = qml.CRX(0.5, wires=[0, 1])
    graph_default = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution_default = graph_default.solve()
    cost_default = solution_default.resource_estimate(op).weighted_cost
    graph_weighted = DecompositionGraph(operations=[op], gate_set={'RZ': 1.0, 'RX': 1.0, 'CNOT': 1.0, 'GlobalPhase': 1.0})
    solution_weighted = graph_weighted.solve()
    cost_weighted = solution_weighted.resource_estimate(op).weighted_cost
    assert cost_weighted == pytest.approx(cost_default)
    graph_doubled = DecompositionGraph(operations=[op], gate_set={'RZ': 2.0, 'RX': 2.0, 'CNOT': 2.0, 'GlobalPhase': 2.0})
    solution_doubled = graph_doubled.solve()
    cost_doubled = solution_doubled.resource_estimate(op).weighted_cost
    assert cost_doubled == pytest.approx(2.0 * cost_default)

# === Segment 2 ===
import pytest
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph
from pennylane.exceptions import DecompositionError

def test_decomposition_returns_rule_for_solved_operator_s2_1():
    """Test that DecompGraphSolution.decomposition returns the optimal DecompositionRule."""
    op = qml.CRX(0.5, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    rule = solution.decomposition(op)
    assert rule is not None
    assert callable(rule)
    with qml.queuing.AnnotatedQueue() as q:
        rule(*op.parameters, wires=op.wires, **op.hyperparameters)
    assert len(q.queue) > 0

def test_decomposition_with_work_wires_s2_2():
    """Test that DecompGraphSolution.decomposition works with a work wire constraint."""
    op = qml.CRX(0.5, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve(num_work_wires=2)
    rule = solution.decomposition(op, num_work_wires=2)
    assert rule is not None
    assert callable(rule)
    with qml.queuing.AnnotatedQueue() as q:
        rule(*op.parameters, wires=op.wires, **op.hyperparameters)
    assert len(q.queue) > 0

def test_decomposition_raises_for_unsolved_operator_s2_3():
    """Test that DecompGraphSolution.decomposition raises when the operator is unsolved."""
    op = qml.CRX(0.5, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    other_op = qml.CRY(0.3, wires=[0, 1])
    with pytest.raises(DecompositionError):
        solution.decomposition(other_op)

# === Segment 3 ===
import pytest
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, _OperatorNode
from pennylane.decomposition.decomposition_rule import DecompositionRule
from pennylane.decomposition.resources import resource_rep

def _make_rule_s3(resources, work_wires=None):

    def _impl(*args, **kwargs):
        pass
    return DecompositionRule(_impl, resources=resources, work_wires=work_wires)

def test_add_op_node_marks_work_wire_dependent_s3_1():
    """Covers lines 308 and 314-322: an operator whose decomposition depends on work wires
    gets replaced by a work-wire-dependent node and is recorded in _work_wire_dependent_ops."""
    op = resource_rep(qml.RX)
    rule = _make_rule_s3({qml.RZ: 1}, work_wires={'zeroed': 1})
    graph = DecompositionGraph(operations=[op], gate_set={qml.RZ}, fixed_decomps={qml.RX: rule})
    assert op in graph._work_wire_dependent_ops
    nodes = graph._op_to_op_nodes[op]
    assert len(nodes) == 1
    node = next(iter(nodes))
    assert node.work_wire_dependent is True
    assert node.op == op
    idx = graph._all_op_indices[node]
    assert graph._graph[idx] is node
    assert graph._graph[idx].work_wire_dependent is True
    old_node = _OperatorNode(op, 0, False)
    assert old_node not in graph._all_op_indices

def test_add_op_node_work_wire_dependent_via_child_s3_2():
    """Covers lines 308 and 314-322 when the work-wire dependence is inherited from a
    child operator's decomposition rather than the operator's own decomposition."""
    rx_rule = _make_rule_s3({qml.RY: 1})
    ry_rule = _make_rule_s3({qml.RZ: 1}, work_wires={'zeroed': 1})
    op = resource_rep(qml.RX)
    graph = DecompositionGraph(operations=[op], gate_set={qml.RZ}, fixed_decomps={qml.RX: rx_rule, qml.RY: ry_rule})
    assert op in graph._work_wire_dependent_ops
    ry_op = resource_rep(qml.RY)
    assert ry_op in graph._work_wire_dependent_ops
    nodes = graph._op_to_op_nodes[op]
    assert len(nodes) == 1
    node = next(iter(nodes))
    assert node.work_wire_dependent is True

def test_add_op_node_known_work_wire_dependent_skips_update_s3_3():
    """Covers the branch where known_work_wire_dependent is True so the update block
    (lines 314-322) is skipped even though the decomposition is work-wire dependent."""
    op = resource_rep(qml.RX)
    rule = _make_rule_s3({qml.RZ: 1}, work_wires={'zeroed': 1})
    graph = DecompositionGraph(operations=[op], gate_set={qml.RZ}, fixed_decomps={qml.RX: rule})
    idx = graph._add_op_node(op, 1)
    assert idx in graph._all_op_indices.values()
    assert op in graph._work_wire_dependent_ops

# === Segment 4 ===
import pytest
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, _OperatorNode
from pennylane.decomposition.decomposition_rule import DecompositionRule
from pennylane.decomposition.resources import resource_rep

def test_add_decomp_returns_none_when_rule_not_applicable_s4_1():
    """Line 336: _add_decomp returns None when the rule is not applicable."""
    graph = DecompositionGraph(operations=[], gate_set={qml.RX})

    def impl(wires):
        qml.RX(0.1, wires=wires)
    rule = DecompositionRule(impl, resources={qml.RX: 1})
    rule.add_condition(lambda **kwargs: False)
    op = resource_rep(qml.RX)
    op_node = _OperatorNode(op, 0)
    op_idx = graph._graph.add_node(op_node)
    num_nodes_before = graph._graph.num_nodes()
    result = graph._add_decomp(rule, op_node, op_idx, 0)
    assert result is None
    assert graph._graph.num_nodes() == num_nodes_before

def test_add_decomp_empty_gate_counts_connects_start_to_decomp_node_s4_2():
    """Line 347: empty gate_counts connects the start node to the decomposition node."""
    graph = DecompositionGraph(operations=[], gate_set={qml.RX})

    def impl(wires):
        pass
    rule = DecompositionRule(impl, resources={})
    op = resource_rep(qml.RX)
    op_node = _OperatorNode(op, 0)
    op_idx = graph._graph.add_node(op_node)
    result = graph._add_decomp(rule, op_node, op_idx, 0)
    assert result is not None
    assert result.decomp_resource.gate_counts == {}
    d_node_idx = graph._graph.node_indices()[-1]
    assert graph._graph.has_edge(graph._start, d_node_idx)
    assert graph._graph.get_edge_data(graph._start, d_node_idx) == 0
    assert graph._graph.has_edge(d_node_idx, op_idx)

# === Segment 5 ===
import pytest
from pennylane.decomposition.decomposition_graph import _OperatorNode
from pennylane.decomposition.resources import CompressedResourceOp
import pennylane as qml

def test_operator_node_eq_with_non_operator_node_returns_false_s5_1():
    """Line 104: __eq__ returns False when other is not an _OperatorNode."""
    op = CompressedResourceOp(qml.RX)
    node = _OperatorNode(op=op, num_work_wire_not_available=0, work_wire_dependent=False)
    assert node.__eq__(object()) is False
    assert node.__eq__(None) is False
    assert node.__eq__('not a node') is False
    assert node.__eq__(42) is False
    assert (node == object()) is False
    assert (node == None) is False

def test_operator_node_eq_work_wire_dependent_branch_s5_2():
    """Lines 106: __eq__ compares num_work_wire_not_available when work_wire_dependent is True."""
    op = CompressedResourceOp(qml.RX)
    node_a = _OperatorNode(op=op, num_work_wire_not_available=0, work_wire_dependent=True)
    node_b = _OperatorNode(op=op, num_work_wire_not_available=0, work_wire_dependent=True)
    node_c = _OperatorNode(op=op, num_work_wire_not_available=1, work_wire_dependent=True)
    assert node_a.__eq__(node_b) is True
    assert (node_a == node_b) is True
    assert node_a.__eq__(node_c) is False
    assert (node_a == node_c) is False
    other_op = CompressedResourceOp(qml.RY)
    node_d = _OperatorNode(op=other_op, num_work_wire_not_available=0, work_wire_dependent=True)
    assert node_a.__eq__(node_d) is False
    assert (node_a == node_d) is False

def test_operator_node_eq_not_work_wire_dependent_branch_s5_3():
    """Verify the fallback branch (work_wire_dependent False) ignores work wire budget."""
    op = CompressedResourceOp(qml.RX)
    node_a = _OperatorNode(op=op, num_work_wire_not_available=0, work_wire_dependent=False)
    node_b = _OperatorNode(op=op, num_work_wire_not_available=5, work_wire_dependent=False)
    assert node_a.__eq__(node_b) is True
    assert (node_a == node_b) is True
    other_op = CompressedResourceOp(qml.RY)
    node_c = _OperatorNode(op=other_op, num_work_wire_not_available=0, work_wire_dependent=False)
    assert node_a.__eq__(node_c) is False
    assert (node_a == node_c) is False

# === Segment 6 ===
import pytest
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph
from pennylane.decomposition.decomposition_rule import null_decomp
from pennylane.decomposition.resources import CompressedResourceOp
from pennylane.decomposition.symbolic_decomposition import decompose_to_base, flip_pow_adjoint, merge_powers, repeat_pow_base

def _make_pow_op(base_class, z):
    return CompressedResourceOp(qml.ops.Pow, {'base_class': base_class, 'z': z})

def test_get_pow_decompositions_z_zero_s6_1():
    """Line 425-426: z == 0 returns null_decomp."""
    op = _make_pow_op(qml.RX, 0)
    result = DecompositionGraph._get_pow_decompositions(op)
    assert result == [null_decomp]

def test_get_pow_decompositions_z_one_s6_2():
    """Line 428-429: z == 1 returns decompose_to_base."""
    op = _make_pow_op(qml.RX, 1)
    result = DecompositionGraph._get_pow_decompositions(op)
    assert result == [decompose_to_base]

def test_get_pow_decompositions_base_is_pow_s6_3():
    """Line 432-433: base_class is Pow returns merge_powers."""
    op = _make_pow_op(qml.ops.Pow, 2)
    result = DecompositionGraph._get_pow_decompositions(op)
    assert result == [merge_powers]

def test_get_pow_decompositions_base_is_adjoint_s6_4():
    """Line 436-437: base_class is Adjoint returns flip_pow_adjoint."""
    op = _make_pow_op(qml.ops.Adjoint, 2)
    result = DecompositionGraph._get_pow_decompositions(op)
    assert result == [flip_pow_adjoint]

def test_get_pow_decompositions_general_case_s6_5():
    """Line 440: general case returns repeat_pow_base."""
    op = _make_pow_op(qml.RX, 3)
    result = DecompositionGraph._get_pow_decompositions(op)
    assert result == [repeat_pow_base]
