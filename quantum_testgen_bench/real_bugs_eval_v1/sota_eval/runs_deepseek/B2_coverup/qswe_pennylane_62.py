# === Segment 0 ===
import pytest
import rustworkx as rx
from rustworkx.visit import PruneSearch
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionSearchVisitor, _DecompositionNode, _OperatorNode, WorkWireSpec
from pennylane.decomposition.resources import Resources, resource_rep

def _make_visitor(graph, gate_set=None, original_op_indices=None, num_available_work_wires=None):
    return DecompositionSearchVisitor(graph, gate_set or {}, original_op_indices if original_op_indices is not None else set(), num_available_work_wires, True)

def _make_decomp_node(decomp_resource, work_wire_spec=None, num_work_wire_not_available=0):
    return _DecompositionNode(rule=None, decomp_resource=decomp_resource, work_wire_spec=work_wire_spec if work_wire_spec is not None else WorkWireSpec(), num_work_wire_not_available=num_work_wire_not_available)

def test_examine_edge_returns_for_operator_target_node_s0_1():
    """Lines 723-724: target node is not a _DecompositionNode -> early return."""
    graph = rx.PyDiGraph()
    src_idx = graph.add_node(None)
    target_idx = graph.add_node(_OperatorNode(op=resource_rep(qml.Hadamard), num_work_wire_not_available=0))
    graph.add_edge(src_idx, target_idx, None)
    visitor = _make_visitor(graph)
    visitor.examine_edge((src_idx, target_idx, None))
    assert target_idx not in visitor.distances
    assert visitor._n_edges_examined[target_idx] == 0

def test_examine_edge_returns_when_src_node_is_none_s0_2():
    """Lines 726-730: target is decomposition node, src is None -> initialize distance then return."""
    graph = rx.PyDiGraph()
    src_idx = graph.add_node(None)
    decomp_node = _make_decomp_node(Resources({resource_rep(qml.Hadamard): 1}))
    target_idx = graph.add_node(decomp_node)
    graph.add_edge(src_idx, target_idx, None)
    visitor = _make_visitor(graph)
    visitor.examine_edge((src_idx, target_idx, None))
    assert target_idx in visitor.distances
    assert visitor.distances[target_idx] == Resources()
    assert visitor._n_edges_examined[target_idx] == 0

def test_examine_edge_prunes_when_decomposition_not_feasible_s0_3():
    """Lines 733-734: infeasible decomposition raises PruneSearch."""
    graph = rx.PyDiGraph()
    src_idx = graph.add_node(_OperatorNode(op=resource_rep(qml.Hadamard), num_work_wire_not_available=0))
    decomp_node = _make_decomp_node(Resources({resource_rep(qml.Hadamard): 1}), work_wire_spec=WorkWireSpec(zeroed=5))
    target_idx = graph.add_node(decomp_node)
    graph.add_edge(src_idx, target_idx, None)
    visitor = _make_visitor(graph, num_available_work_wires=1)
    visitor.distances[src_idx] = Resources({resource_rep(qml.Hadamard): 1})
    with pytest.raises(PruneSearch):
        visitor.examine_edge((src_idx, target_idx, None))

def test_examine_edge_updates_distances_and_work_wires_s0_4():
    """Lines 736-741: distance accumulation and work wire max update."""
    graph = rx.PyDiGraph()
    src_op = resource_rep(qml.Hadamard)
    src_idx = graph.add_node(_OperatorNode(op=src_op, num_work_wire_not_available=0))
    decomp_node = _make_decomp_node(Resources({src_op: 2}))
    target_idx = graph.add_node(decomp_node)
    graph.add_edge(src_idx, target_idx, None)
    visitor = _make_visitor(graph)
    visitor.distances[src_idx] = Resources({src_op: 3})
    visitor.num_work_wires_used[src_idx] = 4
    visitor.examine_edge((src_idx, target_idx, None))
    assert visitor.distances[target_idx] == Resources({src_op: 6})
    assert visitor._n_edges_examined[target_idx] == 1
    assert visitor.num_work_wires_used[target_idx] == 4

def test_examine_edge_prunes_when_not_all_edges_examined_s0_5():
    """Lines 745-750: fewer edges examined than gate counts -> PruneSearch."""
    graph = rx.PyDiGraph()
    op_a = resource_rep(qml.Hadamard)
    op_b = resource_rep(qml.PauliX)
    src_idx = graph.add_node(_OperatorNode(op=op_a, num_work_wire_not_available=0))
    decomp_node = _make_decomp_node(Resources({op_a: 1, op_b: 1}))
    target_idx = graph.add_node(decomp_node)
    graph.add_edge(src_idx, target_idx, None)
    visitor = _make_visitor(graph)
    visitor.distances[src_idx] = Resources({op_a: 1})
    with pytest.raises(PruneSearch):
        visitor.examine_edge((src_idx, target_idx, None))
    assert visitor._n_edges_examined[target_idx] == 1

def test_examine_edge_does_not_prune_when_all_edges_examined_s0_6():
    """Lines 745-750: all edges examined -> no PruneSearch raised."""
    graph = rx.PyDiGraph()
    op_a = resource_rep(qml.Hadamard)
    src_idx = graph.add_node(_OperatorNode(op=op_a, num_work_wire_not_available=0))
    decomp_node = _make_decomp_node(Resources({op_a: 1}))
    target_idx = graph.add_node(decomp_node)
    graph.add_edge(src_idx, target_idx, None)
    visitor = _make_visitor(graph)
    visitor.distances[src_idx] = Resources({op_a: 1})
    visitor.examine_edge((src_idx, target_idx, None))
    assert visitor._n_edges_examined[target_idx] == 1
    assert visitor.distances[target_idx] == Resources({op_a: 1})

def test_examine_edge_initializes_distance_when_missing_s0_7():
    """Lines 726-727: target_idx not in distances -> initialized to empty Resources."""
    graph = rx.PyDiGraph()
    op_a = resource_rep(qml.Hadamard)
    src_idx = graph.add_node(_OperatorNode(op=op_a, num_work_wire_not_available=0))
    decomp_node = _make_decomp_node(Resources({op_a: 1}))
    target_idx = graph.add_node(decomp_node)
    graph.add_edge(src_idx, target_idx, None)
    visitor = _make_visitor(graph)
    visitor.distances[src_idx] = Resources({op_a: 2})
    assert target_idx not in visitor.distances
    visitor.examine_edge((src_idx, target_idx, None))
    assert target_idx in visitor.distances
    assert visitor.distances[target_idx] == Resources({op_a: 2})

# === Segment 1 ===
import pytest
import rustworkx as rx
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompositionSearchVisitor, _OperatorNode, _DecompositionNode
from pennylane.decomposition.resources import CompressedResourceOp, Resources

def test_edge_relaxed_from_start_to_operator_node_s1_1():
    """Covers lines 754-760: src node is None (the start node) and target is an _OperatorNode."""
    graph = rx.PyDiGraph()
    start = graph.add_node(None)
    op = CompressedResourceOp(qml.RX, {'phi': 0.5})
    op_node = _OperatorNode(op, 0)
    op_idx = graph.add_node(op_node)
    graph.add_edge(start, op_idx, 1.0)
    gate_set = {'RX': 2.5}
    visitor = DecompositionSearchVisitor(graph, gate_set, {op_idx})
    visitor.edge_relaxed((start, op_idx, 1.0))
    assert op_idx in visitor.distances
    assert visitor.distances[op_idx] == Resources({op: 1}, 2.5)
    assert visitor.num_work_wires_used[op_idx] == 0

def test_edge_relaxed_to_decomposition_node_s1_2():
    """Covers lines 761-762: target is a _DecompositionNode, work wires accumulate."""
    graph = rx.PyDiGraph()
    start = graph.add_node(None)
    op = CompressedResourceOp(qml.RX, {'phi': 0.5})
    op_node = _OperatorNode(op, 0)
    op_idx = graph.add_node(op_node)

    class _FakeWorkWireSpec:
        total = 3

    class _FakeRule:
        pass
    d_node = _DecompositionNode(rule=_FakeRule(), decomp_resource=Resources({op: 1}, 1.0), work_wire_spec=_FakeWorkWireSpec(), num_work_wire_not_available=0)
    d_idx = graph.add_node(d_node)
    graph.add_edge(start, d_idx, 0.0)
    visitor = DecompositionSearchVisitor(graph, {'RX': 1.0}, {op_idx})
    visitor.num_work_wires_used[d_idx] = 1
    visitor.edge_relaxed((start, d_idx, 0.0))
    assert visitor.num_work_wires_used[d_idx] == 4

def test_edge_relaxed_to_operator_node_from_non_start_s1_3():
    """Covers lines 763-766: target is an _OperatorNode and src is not None."""
    graph = rx.PyDiGraph()
    start = graph.add_node(None)
    op = CompressedResourceOp(qml.RX, {'phi': 0.5})
    op_node = _OperatorNode(op, 0)
    op_idx = graph.add_node(op_node)

    class _FakeWorkWireSpec:
        total = 0

    class _FakeRule:
        pass
    d_node = _DecompositionNode(rule=_FakeRule(), decomp_resource=Resources({op: 1}, 1.0), work_wire_spec=_FakeWorkWireSpec(), num_work_wire_not_available=0)
    d_idx = graph.add_node(d_node)
    graph.add_edge(start, d_idx, 0.0)
    graph.add_edge(d_idx, op_idx, 0.0)
    visitor = DecompositionSearchVisitor(graph, {'RX': 1.0}, {op_idx})
    visitor.distances[d_idx] = Resources({op: 2}, 2.0)
    visitor.num_work_wires_used[d_idx] = 5
    visitor.edge_relaxed((d_idx, op_idx, 0.0))
    assert visitor.predecessors[op_idx] == d_idx
    assert visitor.distances[op_idx] == Resources({op: 2}, 2.0)
    assert visitor.num_work_wires_used[op_idx] == 5

def test_edge_relaxed_via_full_dijkstra_search_s1_4():
    """End-to-end: run a real Dijkstra search so edge_relaxed is triggered by rustworkx."""
    op = qml.CRX(0.5, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    assert solution.is_solved_for(op)
    estimate = solution.resource_estimate(op)
    assert estimate.num_gates > 0

# === Segment 2 ===
import pytest
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph
from pennylane.decomposition.resources import CompressedResourceOp

def test_decomposition_graph_dict_gate_set_weights_s2_1():
    """Test that passing a dict gate_set sets _gate_set_weights with the given weights."""
    gate_set = {qml.CNOT: 10.0, qml.H: 1.0}
    graph = DecompositionGraph(operations=[qml.CNOT(wires=[0, 1])], gate_set=gate_set)
    assert graph._gate_set_weights == {'CNOT': 10.0, 'Hadamard': 1.0}

def test_decomposition_graph_dict_gate_set_weights_with_strings_s2_2():
    """Test dict gate_set with string keys and operator type keys."""
    gate_set = {'CNOT': 5.0, qml.H: 2.0}
    graph = DecompositionGraph(operations=[qml.CNOT(wires=[0, 1])], gate_set=gate_set)
    assert graph._gate_set_weights == {'CNOT': 5.0, 'Hadamard': 2.0}

def test_decomposition_graph_dict_gate_set_weights_with_compressed_resource_op_s2_3():
    """Test dict gate_set with CompressedResourceOp keys."""
    op_rep = CompressedResourceOp(qml.CNOT)
    gate_set = {op_rep: 3.0, qml.H: 1.0}
    graph = DecompositionGraph(operations=[qml.CNOT(wires=[0, 1])], gate_set=gate_set)
    assert graph._gate_set_weights == {'CNOT': 3.0, 'Hadamard': 1.0}

def test_decomposition_graph_set_gate_set_default_weights_s2_4():
    """Test that a set gate_set assigns default weight 1.0 to all gates."""
    gate_set = {qml.CNOT, qml.H}
    graph = DecompositionGraph(operations=[qml.CNOT(wires=[0, 1])], gate_set=gate_set)
    assert graph._gate_set_weights == {'CNOT': 1.0, 'Hadamard': 1.0}

def test_decomposition_graph_dict_gate_set_solve_s2_5():
    """Test that a graph constructed with a dict gate_set can be solved."""
    gate_set = {qml.CNOT: 10.0, qml.H: 1.0}
    graph = DecompositionGraph(operations=[qml.CNOT(wires=[0, 1])], gate_set=gate_set)
    solution = graph.solve()
    assert solution is not None
    assert graph._gate_set_weights == {'CNOT': 10.0, 'Hadamard': 1.0}

# === Segment 3 ===
import warnings
import pytest
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph

def test_solve_warns_when_unsolved_ops_s3_1():
    """Test that solve() warns when some operations cannot be decomposed to the gate set."""

    class MyUnsolvableOp(qml.operation.Operator):
        num_wires = 1
    op = MyUnsolvableOp(wires=[0])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT'})
    with pytest.warns(UserWarning, match='unable to find a decomposition'):
        solution = graph.solve()
    assert solution is not None
    assert not solution.is_solved_for(op)

def test_solve_warns_multiple_unsolved_ops_s3_2():
    """Test that solve() warns with multiple unsolved operations and reports their names."""

    class MyUnsolvableOpA(qml.operation.Operator):
        num_wires = 1

    class MyUnsolvableOpB(qml.operation.Operator):
        num_wires = 1
    op_a = MyUnsolvableOpA(wires=[0])
    op_b = MyUnsolvableOpB(wires=[1])
    graph = DecompositionGraph(operations=[op_a, op_b], gate_set={'RZ', 'RX', 'CNOT'})
    with pytest.warns(UserWarning) as record:
        solution = graph.solve()
    assert len(record) == 1
    msg = str(record[0].message)
    assert 'MyUnsolvableOpA' in msg
    assert 'MyUnsolvableOpB' in msg
    assert solution is not None

def test_solve_no_warning_when_all_solved_s3_3():
    """Test that solve() does not warn when all operations are solvable."""
    op = qml.CNOT(wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'CNOT', 'RZ', 'RX'})
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        solution = graph.solve()
    user_warnings = [w for w in record if issubclass(w.category, UserWarning)]
    assert len(user_warnings) == 0
    assert solution is not None

def test_solve_warns_with_lazy_false_s3_4():
    """Test that solve() with lazy=False still warns for unsolved ops."""

    class MyUnsolvableOp(qml.operation.Operator):
        num_wires = 1
    op = MyUnsolvableOp(wires=[0])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT'})
    with pytest.warns(UserWarning, match='unable to find a decomposition'):
        solution = graph.solve(lazy=False)
    assert solution is not None

# === Segment 4 ===
import pytest
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph

def test_decomposition_returns_rule_for_solved_operator_s4_1():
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

def test_decomposition_with_work_wires_argument_s4_2():
    """Test that DecompGraphSolution.decomposition respects the num_work_wires argument."""
    op = qml.CRX(0.5, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve(num_work_wires=0)
    rule = solution.decomposition(op, num_work_wires=0)
    assert rule is not None
    assert callable(rule)
    with qml.queuing.AnnotatedQueue() as q:
        rule(*op.parameters, wires=op.wires, **op.hyperparameters)
    assert len(q.queue) > 0

def test_decomposition_raises_for_unsolved_operator_s4_3():
    """Test that DecompGraphSolution.decomposition raises when the operator is unsolved."""
    from pennylane.exceptions import DecompositionError
    op = qml.CRX(0.5, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    other_op = qml.CRY(0.3, wires=[0, 1])
    with pytest.raises(DecompositionError):
        solution.decomposition(other_op)

# === Segment 5 ===
import pytest
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph
from pennylane.decomposition.decomposition_rule import DecompositionRule
from pennylane.decomposition.resources import CompressedResourceOp, Resources

def _make_rule(resources, work_wires=None):

    def _impl(*args, **kwargs):
        pass
    return DecompositionRule(_impl, resources=resources, work_wires=work_wires)

def test_add_op_node_work_wire_dependent_update_s5_1(monkeypatch):
    """Covers lines 301 and 307-315: an operator initially assumed work-wire
    independent is later found to be work-wire dependent via one of its
    decompositions, triggering the node replacement logic."""
    op = CompressedResourceOp(qml.RX, {'phi': 0.5})
    sub_op = CompressedResourceOp(qml.RY, {'phi': 0.5})
    rx_rule = _make_rule(resources={sub_op: 1}, work_wires={'zeroed': 1})
    ry_rule = _make_rule(resources={CompressedResourceOp(qml.RZ, {'phi': 0.5}): 1})
    graph = DecompositionGraph(operations=[op], gate_set={qml.RZ}, fixed_decomps={qml.RX: rx_rule, qml.RY: ry_rule})
    assert op in graph._work_wire_dependent_ops
    rx_nodes = graph._op_to_op_nodes[op]
    assert len(rx_nodes) == 1
    rx_node = next(iter(rx_nodes))
    assert rx_node.work_wire_dependent is True
    idx = graph._all_op_indices[rx_node]
    assert graph._graph[idx] is rx_node
    assert graph._graph[idx].work_wire_dependent is True

def test_add_op_node_work_wire_dependent_update_nested_s5_2(monkeypatch):
    """Covers lines 301 and 307-315 when the work-wire dependence is discovered
    through a nested decomposition (grandchild operator uses work wires)."""
    op = CompressedResourceOp(qml.RX, {'phi': 0.5})
    mid_op = CompressedResourceOp(qml.RY, {'phi': 0.5})
    leaf_op = CompressedResourceOp(qml.RZ, {'phi': 0.5})
    rx_rule = _make_rule(resources={mid_op: 1})
    ry_rule = _make_rule(resources={leaf_op: 1}, work_wires={'borrowed': 1})
    rz_rule = _make_rule(resources={CompressedResourceOp(qml.PhaseShift, {'phi': 0.5}): 1})
    graph = DecompositionGraph(operations=[op], gate_set={qml.PhaseShift}, fixed_decomps={qml.RX: rx_rule, qml.RY: ry_rule, qml.RZ: rz_rule})
    assert op in graph._work_wire_dependent_ops
    assert mid_op in graph._work_wire_dependent_ops
    for o in (op, mid_op):
        nodes = graph._op_to_op_nodes[o]
        assert len(nodes) == 1
        node = next(iter(nodes))
        assert node.work_wire_dependent is True
        idx = graph._all_op_indices[node]
        assert graph._graph[idx] is node
        assert graph._graph[idx].work_wire_dependent is True

def test_add_op_node_work_wire_dependent_already_known_s5_3(monkeypatch):
    """Covers the branch where the operator is already known to be work-wire
    dependent, so line 301 is not executed (known_work_wire_dependent is True)."""
    op = CompressedResourceOp(qml.RX, {'phi': 0.5})
    sub_op = CompressedResourceOp(qml.RY, {'phi': 0.5})
    rx_rule = _make_rule(resources={sub_op: 1}, work_wires={'zeroed': 1})
    ry_rule = _make_rule(resources={CompressedResourceOp(qml.RZ, {'phi': 0.5}): 1})
    graph = DecompositionGraph(operations=[op], gate_set={qml.RZ}, fixed_decomps={qml.RX: rx_rule, qml.RY: ry_rule})
    graph._work_wire_dependent_ops.add(op)
    idx = graph._add_op_node(op, 0)
    assert idx in graph._all_op_indices.values()
    assert op in graph._work_wire_dependent_ops

# === Segment 6 ===
import pytest
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, _OperatorNode
from pennylane.decomposition.decomposition_rule import DecompositionRule
from pennylane.decomposition.resources import CompressedResourceOp

def test_add_decomp_returns_none_when_rule_not_applicable_s6_1():
    """Line 329: _add_decomp returns None when the rule is not applicable."""
    graph = DecompositionGraph(operations=[], gate_set={qml.RX})

    def dummy_impl(wires):
        qml.RX(0.1, wires=wires)
    rule = DecompositionRule(dummy_impl, resources={qml.RX: 1})
    rule.add_condition(lambda **kwargs: False)
    op = CompressedResourceOp(qml.RX, {'theta': 0.1})
    op_node = _OperatorNode(op, 0)
    op_idx = graph._graph.add_node(op_node)
    result = graph._add_decomp(rule, op_node, op_idx, 0)
    assert result is None

def test_add_decomp_empty_gate_counts_adds_start_edge_s6_2():
    """Line 340: _add_decomp adds an edge from _start when gate_counts is empty."""
    graph = DecompositionGraph(operations=[], gate_set={qml.RX})

    def dummy_impl(wires):
        pass
    rule = DecompositionRule(dummy_impl, resources={})
    assert rule.is_applicable()
    op = CompressedResourceOp(qml.RX, {'theta': 0.1})
    op_node = _OperatorNode(op, 0)
    op_idx = graph._graph.add_node(op_node)
    num_nodes_before = graph._graph.num_nodes()
    result = graph._add_decomp(rule, op_node, op_idx, 0)
    assert result is not None
    assert graph._graph.num_nodes() == num_nodes_before + 1
    d_node_idx = graph._graph.num_nodes() - 1
    assert graph._graph.has_edge(graph._start, d_node_idx)
    assert graph._graph.get_edge_data(graph._start, d_node_idx) == 0
    assert graph._graph.has_edge(d_node_idx, op_idx)

# === Segment 7 ===
import pytest
from pennylane.decomposition.decomposition_graph import _OperatorNode
from pennylane.decomposition.resources import CompressedResourceOp
from pennylane.operation import Operator

class _DummyOperator(Operator):
    num_wires = 1

def test_operator_node_eq_returns_false_for_non_operator_node_s7_1():
    op = CompressedResourceOp(_DummyOperator)
    node = _OperatorNode(op=op, num_work_wire_not_available=0)
    assert node.__eq__(object()) is False
    assert node.__eq__(None) is False
    assert node.__eq__('not a node') is False

def test_operator_node_eq_compares_work_wire_budget_when_dependent_s7_2():
    op = CompressedResourceOp(_DummyOperator)
    node_a = _OperatorNode(op=op, num_work_wire_not_available=1, work_wire_dependent=True)
    node_b = _OperatorNode(op=op, num_work_wire_not_available=1, work_wire_dependent=True)
    node_c = _OperatorNode(op=op, num_work_wire_not_available=2, work_wire_dependent=True)
    assert node_a == node_b
    assert node_a != node_c
    assert node_a.__eq__(node_b) is True
    assert node_a.__eq__(node_c) is False

# === Segment 8 ===
import pytest
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph
from pennylane.decomposition.decomposition_rule import null_decomp
from pennylane.decomposition.resources import CompressedResourceOp
from pennylane.decomposition.symbolic_decomposition import decompose_to_base, flip_pow_adjoint, merge_powers, repeat_pow_base

def test_get_pow_decompositions_z_zero_s8_1():
    """Line 418-419: z == 0 returns [null_decomp]."""
    op = CompressedResourceOp(qml.ops.Pow, {'base_class': qml.RX, 'z': 0})
    result = DecompositionGraph._get_pow_decompositions(op)
    assert result == [null_decomp]

def test_get_pow_decompositions_z_one_s8_2():
    """Line 421-422: z == 1 returns [decompose_to_base]."""
    op = CompressedResourceOp(qml.ops.Pow, {'base_class': qml.RX, 'z': 1})
    result = DecompositionGraph._get_pow_decompositions(op)
    assert result == [decompose_to_base]

def test_get_pow_decompositions_base_is_pow_s8_3():
    """Line 425-426: base_class is Pow returns [merge_powers]."""
    op = CompressedResourceOp(qml.ops.Pow, {'base_class': qml.ops.Pow, 'z': 2})
    result = DecompositionGraph._get_pow_decompositions(op)
    assert result == [merge_powers]

def test_get_pow_decompositions_base_is_adjoint_s8_4():
    """Line 429-430: base_class is Adjoint returns [flip_pow_adjoint]."""
    op = CompressedResourceOp(qml.ops.Pow, {'base_class': qml.ops.Adjoint, 'z': 2})
    result = DecompositionGraph._get_pow_decompositions(op)
    assert result == [flip_pow_adjoint]

def test_get_pow_decompositions_general_case_s8_5():
    """Line 433: general case returns [repeat_pow_base]."""
    op = CompressedResourceOp(qml.ops.Pow, {'base_class': qml.RX, 'z': 2})
    result = DecompositionGraph._get_pow_decompositions(op)
    assert result == [repeat_pow_base]

# === Segment 9 ===
import pytest
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompGraphSolution, DecompositionGraph, DecompositionSearchVisitor, _OperatorNode
from pennylane.decomposition.resources import resource_rep

def _make_solution_with_solved_op(op, num_work_wires):
    """Build a DecompGraphSolution whose visitor marks the op node as solved."""
    graph = DecompositionGraph(operations=[op], gate_set={'CNOT'})
    solution = graph.solve(num_work_wires=num_work_wires)
    op_rep = resource_rep(type(op), **op.resource_params)
    op_nodes = solution._op_to_op_nodes[op_rep]
    assert len(op_nodes) >= 1
    for node in op_nodes:
        idx = solution._all_op_indices[node]
        if idx not in solution._visitor.predecessors:
            solution._visitor.predecessors[idx] = -1
    return (solution, op_rep, op_nodes)

def test_all_solutions_returns_true_when_visitor_work_wires_is_none_s9_1():
    """Line 560: visitor.num_available_work_wires is None -> _is_feasible returns True."""
    op = qml.CNOT(wires=[0, 1])
    solution, op_rep, op_nodes = _make_solution_with_solved_op(op, num_work_wires=None)
    assert solution._visitor.num_available_work_wires is None
    all_sols = list(solution._all_solutions(solution._visitor, op, None))
    assert len(all_sols) >= 1
    assert all((isinstance(n, _OperatorNode) for n in all_sols))
    assert set(all_sols).issubset(op_nodes)
    assert solution.is_solved_for(op, num_work_wires=None) is True

def test_all_solutions_returns_true_when_num_work_wires_is_none_s9_2():
    """Line 560: num_work_wires is None (while visitor has a value) -> _is_feasible returns True."""
    op = qml.CNOT(wires=[0, 1])
    solution, op_rep, op_nodes = _make_solution_with_solved_op(op, num_work_wires=0)
    assert solution._visitor.num_available_work_wires == 0
    all_sols = list(solution._all_solutions(solution._visitor, op, None))
    assert len(all_sols) >= 1
    assert all((isinstance(n, _OperatorNode) for n in all_sols))
    assert set(all_sols).issubset(op_nodes)
    assert solution.is_solved_for(op, num_work_wires=None) is True

def test_all_solutions_feasibility_check_with_concrete_work_wires_s9_3():
    """Exercise the non-short-circuit branch of _is_feasible (num_work_wires comparison)."""
    op = qml.CNOT(wires=[0, 1])
    solution, op_rep, op_nodes = _make_solution_with_solved_op(op, num_work_wires=0)
    assert solution._visitor.num_available_work_wires is not None
    all_sols = list(solution._all_solutions(solution._visitor, op, 0))
    assert len(all_sols) >= 1
    assert all((isinstance(n, _OperatorNode) for n in all_sols))
    assert set(all_sols).issubset(op_nodes)
    assert solution.is_solved_for(op, num_work_wires=0) is True

def test_all_solutions_unknown_op_returns_empty_s9_4():
    """Cover the early-return branch when op_rep is not in _op_to_op_nodes."""
    op = qml.CNOT(wires=[0, 1])
    solution, _, _ = _make_solution_with_solved_op(op, num_work_wires=0)
    other_op = qml.Hadamard(wires=[0])
    all_sols = list(solution._all_solutions(solution._visitor, other_op, 0))
    assert all_sols == []
    assert solution.is_solved_for(other_op, num_work_wires=0) is False

def test_all_solutions_unsolved_op_filtered_out_s9_5():
    """Cover the _is_solved filter returning False for an op node not in predecessors."""
    op = qml.CNOT(wires=[0, 1])
    solution, op_rep, op_nodes = _make_solution_with_solved_op(op, num_work_wires=0)
    for node in op_nodes:
        idx = solution._all_op_indices[node]
        solution._visitor.predecessors.pop(idx, None)
    all_sols = list(solution._all_solutions(solution._visitor, op, 0))
    assert all_sols == []
    assert solution.is_solved_for(op, num_work_wires=0) is False
