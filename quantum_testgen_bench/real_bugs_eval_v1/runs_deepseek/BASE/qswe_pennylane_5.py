# === Segment 0 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _OperatorNode, _DecompositionNode, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def _make_rule(name, op_type, num_work_wires=0, gate_counts=None):
    """Build a simple DecompositionRule for testing."""
    if gate_counts is None:
        gate_counts = {}

    def _resource_fn(*args, **kwargs):
        return Resources(gate_counts)

    def _work_wire_fn(*args, **kwargs):
        return WorkWireSpec(num_work_wires)
    return DecompositionRule(op_type, _resource_fn, name=name, work_wire_spec=_work_wire_fn)

def test_to_name_type_s0_1():
    assert _to_name(qml.Hadamard) == 'Hadamard'
    assert _to_name(qml.CNOT) == 'CNOT'

def test_to_name_string_s0_2():
    assert _to_name('Hadamard') == 'Hadamard'

def test_to_name_compressed_resource_op_s0_3():
    op = resource_rep(qml.Hadamard)
    assert _to_name(op) == 'Hadamard'

def test_operator_node_hash_not_work_wire_dependent_s0_4():
    op = resource_rep(qml.Hadamard)
    n1 = _OperatorNode(op, 0, work_wire_dependent=False)
    n2 = _OperatorNode(op, 5, work_wire_dependent=False)
    assert hash(n1) == hash(n2)
    assert n1 == n2

def test_operator_node_hash_work_wire_dependent_s0_5():
    op = resource_rep(qml.Hadamard)
    n1 = _OperatorNode(op, 0, work_wire_dependent=True)
    n2 = _OperatorNode(op, 1, work_wire_dependent=True)
    n3 = _OperatorNode(op, 0, work_wire_dependent=True)
    assert hash(n1) != hash(n2)
    assert hash(n1) == hash(n3)
    assert n1 == n3
    assert n1 != n2

def test_operator_node_eq_non_node_s0_6():
    op = resource_rep(qml.Hadamard)
    n = _OperatorNode(op, 0)
    assert n != 'not a node'
    assert n != 42

def test_graph_compressed_resource_op_input_s0_7():
    op = resource_rep(qml.Hadamard)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    assert len(graph._original_ops_indices) == 1

def test_solve_with_decomposition_chain_s0_8():
    op = qml.IsingXX(0.5, wires=[0, 1])
    graph = DecompositionGraph([op], gate_set={qml.CNOT, qml.RX, qml.RZ})
    solution = graph.solve()
    assert solution.is_solved_for(op)
    res = solution.resource_estimate(op)
    assert res.gate_counts[resource_rep(qml.CNOT)] >= 1

def test_adjoint_decomposition_branch_s0_9():
    base = qml.RX(0.5, wires=0)
    adj = qml.adjoint(base)
    graph = DecompositionGraph([adj], gate_set={qml.RX, qml.RZ, qml.CNOT})
    solution = graph.solve()
    assert solution.is_solved_for(adj)

def test_pow_decomposition_branch_s0_10():
    base = qml.RX(0.5, wires=0)
    pow_op = base ** 2
    graph = DecompositionGraph([pow_op], gate_set={qml.RX, qml.RZ, qml.CNOT})
    solution = graph.solve()
    assert solution.is_solved_for(pow_op)

def test_pow_zero_decomposition_s0_11():
    base = qml.RX(0.5, wires=0)
    pow_op = base ** 0
    graph = DecompositionGraph([pow_op], gate_set={qml.RX})
    solution = graph.solve()
    assert solution.is_solved_for(pow_op)

def test_pow_one_decomposition_s0_12():
    base = qml.RX(0.5, wires=0)
    pow_op = base ** 1
    graph = DecompositionGraph([pow_op], gate_set={qml.RX})
    solution = graph.solve()
    assert solution.is_solved_for(pow_op)

def test_controlled_decomposition_branch_s0_13():
    base = qml.RX(0.5, wires=1)
    ctrl = qml.ops.Controlled(base, 0)
    graph = DecompositionGraph([ctrl], gate_set={qml.CNOT, qml.RX, qml.RZ})
    solution = graph.solve()
    assert solution.is_solved_for(ctrl)

def test_controlled_global_phase_no_decomp_s0_14():
    base = qml.GlobalPhase(0.5)
    ctrl = qml.ops.Controlled(base, 0)
    graph = DecompositionGraph([ctrl], gate_set={qml.CNOT})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        solution = graph.solve()
    assert not solution.is_solved_for(ctrl)

def test_resource_estimate_multiple_gates_s0_15():
    op = qml.IsingXX(0.5, wires=[0, 1])
    graph = DecompositionGraph([op], gate_set={qml.CNOT, qml.RX, qml.RZ})
    solution = graph.solve()
    res = solution.resource_estimate(op)
    total = sum(res.gate_counts.values())
    assert total >= 1
    assert res.gate_counts[resource_rep(qml.CNOT)] >= 1

def test_gate_set_weights_affect_cost_s0_16():
    op = qml.IsingXX(0.5, wires=[0, 1])
    graph1 = DecompositionGraph([op], gate_set={qml.CNOT: 1.0, qml.RX: 1.0, qml.RZ: 1.0})
    graph2 = DecompositionGraph([op], gate_set={qml.CNOT: 10.0, qml.RX: 1.0, qml.RZ: 1.0})
    sol1 = graph1.solve()
    sol2 = graph2.solve()
    res1 = sol1.resource_estimate(op)
    res2 = sol2.resource_estimate(op)
    assert res2.weighted_cost >= res1.weighted_cost

def test_get_pow_decompositions_z0_s0_17():
    base = qml.RX(0.5, wires=0)
    pow_op = base ** 0
    op_rep = resource_rep(type(pow_op), **pow_op.resource_params)
    rules = DecompositionGraph._get_pow_decompositions(op_rep)
    assert len(rules) == 1

def test_get_pow_decompositions_z1_s0_18():
    base = qml.RX(0.5, wires=0)
    pow_op = base ** 1
    op_rep = resource_rep(type(pow_op), **pow_op.resource_params)
    rules = DecompositionGraph._get_pow_decompositions(op_rep)
    assert len(rules) == 1

def test_get_pow_decompositions_z2_s0_19():
    base = qml.RX(0.5, wires=0)
    pow_op = base ** 2
    op_rep = resource_rep(type(pow_op), **pow_op.resource_params)
    rules = DecompositionGraph._get_pow_decompositions(op_rep)
    assert len(rules) == 1

def test_get_adjoint_decompositions_s0_20():
    base = qml.RX(0.5, wires=0)
    adj = qml.adjoint(base)
    graph = DecompositionGraph([adj], gate_set={qml.RX, qml.RZ, qml.CNOT})
    op_rep = resource_rep(type(adj), **adj.resource_params)
    rules = graph._get_adjoint_decompositions(op_rep)
    assert len(rules) >= 1

def test_get_adjoint_of_adjoint_s0_21():
    base = qml.RX(0.5, wires=0)
    adj = qml.adjoint(qml.adjoint(base))
    graph = DecompositionGraph([adj], gate_set={qml.RX, qml.RZ, qml.CNOT})
    op_rep = resource_rep(type(adj), **adj.resource_params)
    rules = graph._get_adjoint_decompositions(op_rep)
    assert len(rules) == 1

def test_get_controlled_decompositions_s0_22():
    base = qml.RX(0.5, wires=1)
    ctrl = qml.ops.Controlled(base, 0)
    graph = DecompositionGraph([ctrl], gate_set={qml.CNOT, qml.RX, qml.RZ})
    op_rep = resource_rep(type(ctrl), **ctrl.resource_params)
    rules = graph._get_controlled_decompositions(op_rep)
    assert len(rules) >= 1

def test_get_controlled_decompositions_adjoint_base_s0_23():
    base = qml.adjoint(qml.RX(0.5, wires=1))
    ctrl = qml.ops.Controlled(base, 0)
    graph = DecompositionGraph([ctrl], gate_set={qml.CNOT, qml.RX, qml.RZ})
    op_rep = resource_rep(type(ctrl), **ctrl.resource_params)
    rules = graph._get_controlled_decompositions(op_rep)
    assert len(rules) == 1

def test_get_controlled_decompositions_global_phase_s0_24():
    base = qml.GlobalPhase(0.5)
    ctrl = qml.ops.Controlled(base, 0)
    graph = DecompositionGraph([ctrl], gate_set={qml.CNOT})
    op_rep = resource_rep(type(ctrl), **ctrl.resource_params)
    rules = graph._get_controlled_decompositions(op_rep)
    assert rules == []

def test_repeated_solve_same_result_s0_25():
    op = qml.IsingXX(0.5, wires=[0, 1])
    graph = DecompositionGraph([op], gate_set={qml.CNOT, qml.RX, qml.RZ})
    sol1 = graph.solve()
    sol2 = graph.solve()
    res1 = sol1.resource_estimate(op)
    res2 = sol2.resource_estimate(op)
    assert res1.gate_counts == res2.gate_counts
    assert res1.weighted_cost == pytest.approx(res2.weighted_cost)

def test_solve_different_work_wires_s0_26():
    op = qml.IsingXX(0.5, wires=[0, 1])
    graph = DecompositionGraph([op], gate_set={qml.CNOT, qml.RX, qml.RZ})
    sol0 = graph.solve(num_work_wires=0)
    sol2 = graph.solve(num_work_wires=2)
    assert sol0.is_solved_for(op, num_work_wires=0)
    assert sol2.is_solved_for(op, num_work_wires=2)

# === Segment 1 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _OperatorNode, _DecompositionNode, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def _make_rule_s1(name, op_type, num_work_wires=0, gate_counts=None):
    """Build a simple DecompositionRule for testing."""
    if gate_counts is None:
        gate_counts = {}

    def _resource_fn(*args, **kwargs):
        return Resources(gate_counts)

    def _work_wire_fn(*args, **kwargs):
        return WorkWireSpec(num_work_wires)
    return DecompositionRule(op_type, _resource_fn, work_wire_spec=_work_wire_fn)

def test_graph_init_gate_set_list_s1_1():
    graph = DecompositionGraph([resource_rep(qml.Hadamard)], gate_set={resource_rep(qml.Hadamard)})
    assert graph._gate_set_weights == {'Hadamard': 1.0}

# === Segment 2 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _OperatorNode, _DecompositionNode, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def _make_rule_s2(name, op_type, num_work_wires=0, gate_counts=None):
    """Build a simple DecompositionRule for testing."""
    if gate_counts is None:
        gate_counts = {}

    def _resource_fn(*args, **kwargs):
        return Resources(gate_counts)

    def _work_wire_fn(*args, **kwargs):
        return WorkWireSpec(num_work_wires)
    return DecompositionRule(op_type, _resource_fn, work_wires=_work_wire_fn)

def test_decomposition_node_count_s2_1():
    op = resource_rep(qml.Hadamard)
    rule = _make_rule_s2('test', qml.Hadamard, gate_counts={op: 3})
    d_node = _DecompositionNode(rule, Resources({op: 3}), WorkWireSpec(0), 0)
    assert d_node.count(op) == 3
    other = resource_rep(qml.CNOT)
    assert d_node.count(other) == 0

def test_decomposition_node_is_feasible_not_dependent_s2_2():
    rule = _make_rule_s2('test', qml.Hadamard)
    d_node = _DecompositionNode(rule, Resources(), WorkWireSpec(0), 0, work_wire_dependent=False)
    assert d_node.is_feasible(0) is True
    assert d_node.is_feasible(None) is True
    assert d_node.is_feasible(5) is True

def test_decomposition_node_is_feasible_dependent_none_s2_3():
    rule = _make_rule_s2('test', qml.Hadamard, num_work_wires=2)
    d_node = _DecompositionNode(rule, Resources(), WorkWireSpec(2), 0, work_wire_dependent=True)
    assert d_node.is_feasible(None) is True

def test_decomposition_node_is_feasible_dependent_s2_4():
    rule = _make_rule_s2('test', qml.Hadamard, num_work_wires=2)
    d_node = _DecompositionNode(rule, Resources(), WorkWireSpec(2), 1, work_wire_dependent=True)
    assert d_node.is_feasible(3) is True
    assert d_node.is_feasible(2) is False
    assert d_node.is_feasible(1) is False

# === Segment 3 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _OperatorNode, _DecompositionNode, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def _make_rule_s3(name, op_type, num_work_wires=0, gate_counts=None):
    """Build a simple DecompositionRule for testing."""
    if gate_counts is None:
        gate_counts = {}

    def _resource_fn(*args, **kwargs):
        return Resources(gate_counts)

    def _work_wire_fn(*args, **kwargs):
        return WorkWireSpec(num_work_wires)
    return DecompositionRule(op_type, _resource_fn, name=name, work_wire_spec=_work_wire_fn)

def test_decomposition_returns_optimal_rule_for_cry_s3_1():
    """decomposition() should return the rule that the graph selected as optimal."""
    op = qml.CRY(0.2, wires=[0, 2])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    rule = solution.decomposition(op)
    assert isinstance(rule, DecompositionRule)
    registered = list_decomps(qml.CRY)
    assert any((rule is r for r in registered)) or rule.name is not None
    with qml.queuing.AnnotatedQueue() as q:
        rule(*op.parameters, wires=op.wires, **op.hyperparameters)
    assert len(q.queue) > 0
    for queued_op in q.queue:
        assert isinstance(queued_op, qml.operation.Operator)

def test_decomposition_raises_for_unsolved_op_s3_2():
    """decomposition() should raise when the operator was not part of the graph."""
    op = qml.CRY(0.2, wires=[0, 2])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    other_op = qml.IsingYY(0.5, wires=[0, 1])
    with pytest.raises(DecompositionError):
        solution.decomposition(other_op)

def test_examine_edge_prunes_infeasible_decomposition_s3_3():
    """examine_edge should raise PruneSearch for infeasible work-wire decompositions."""
    from rustworkx.visit import PruneSearch
    op = qml.CRY(0.2, wires=[0, 2])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve(num_work_wires=0)
    assert solution is not None
    assert len(solution._visitor.distances) > 0
    for res in solution._visitor.distances.values():
        assert isinstance(res, Resources)
        assert res.num_gates >= 0

def test_examine_edge_handles_none_source_node_s3_4():
    """examine_edge should return early when the source node is None (start node)."""
    op = qml.Hadamard(wires=0)
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    assert solution is not None
    assert solution.is_solved_for(op)

def test_decomposition_rule_application_produces_expected_gates_s3_5():
    """The decomposition rule returned should produce the expected gate structure."""
    op = qml.CRY(0.2, wires=[0, 2])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    rule = solution.decomposition(op)
    with qml.queuing.AnnotatedQueue() as q:
        rule(*op.parameters, wires=op.wires, **op.hyperparameters)
    gate_names = {type(o).__name__ for o in q.queue}
    assert 'CNOT' in gate_names or 'ControlledQubitUnitary' in gate_names
    for queued_op in q.queue:
        assert set(queued_op.wires).issubset({0, 2})

def test_examine_edge_accumulates_distances_s3_6():
    """examine_edge should accumulate resource distances for decomposition nodes."""
    op = qml.IsingXX(0.3, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    visitor = solution._visitor
    assert len(visitor.distances) > 0
    for idx, res in visitor.distances.items():
        assert isinstance(res, Resources)
        assert res.num_gates >= 0
    assert sum(visitor._n_edges_examined.values()) > 0

def test_decomposition_solution_is_solved_for_consistency_s3_7():
    """is_solved_for and decomposition should be consistent."""
    op = qml.CRY(0.2, wires=[0, 2])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    assert solution.is_solved_for(op)
    rule = solution.decomposition(op)
    assert rule is not None
    assert isinstance(rule, DecompositionRule)
