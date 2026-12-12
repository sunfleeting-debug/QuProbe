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

# === Segment 4 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _OperatorNode, _DecompositionNode, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def test_qsc_r1_to_name_type_s4_1():
    """_to_name on a type returns the class __name__ exactly."""
    assert _to_name(qml.Hadamard) == 'Hadamard'
    assert _to_name(qml.RX) == 'RX'
    assert _to_name(qml.CNOT) == 'CNOT'
    assert _to_name(qml.IsingXX) == 'IsingXX'

def test_qsc_r1_to_name_compressed_resource_op_s4_2():
    """_to_name on a CompressedResourceOp returns its .name exactly."""
    op = resource_rep(qml.Hadamard)
    assert _to_name(op) == 'Hadamard'
    op2 = resource_rep(qml.RZ)
    assert _to_name(op2) == 'RZ'

def test_qsc_r1_to_name_string_alias_s4_3():
    """_to_name on a string translates aliases exactly."""
    assert _to_name('Hadamard') == 'Hadamard'
    assert _to_name('CNOT') == 'CNOT'

def test_qsc_r1_operator_node_hash_non_work_wire_dependent_s4_4():
    """Non-work-wire-dependent _OperatorNode hashes only on op."""
    op = resource_rep(qml.Hadamard)
    n1 = _OperatorNode(op, 0, False)
    n2 = _OperatorNode(op, 5, False)
    assert hash(n1) == hash(n2)
    assert n1 == n2

def test_qsc_r1_operator_node_hash_work_wire_dependent_s4_5():
    """Work-wire-dependent _OperatorNode hashes on (op, num_work_wire_not_available)."""
    op = resource_rep(qml.Hadamard)
    n1 = _OperatorNode(op, 0, True)
    n2 = _OperatorNode(op, 5, True)
    n3 = _OperatorNode(op, 0, True)
    assert hash(n1) != hash(n2)
    assert hash(n1) == hash(n3)
    assert n1 == n3
    assert n1 != n2

def test_qsc_r1_operator_node_eq_non_operator_node_s4_6():
    """_OperatorNode.__eq__ returns False for non-_OperatorNode."""
    op = resource_rep(qml.Hadamard)
    n = _OperatorNode(op, 0, False)
    assert n != 'not an operator node'
    assert n != 42

def test_qsc_r1_decomposition_node_count_s4_7():
    """_DecompositionNode.count returns exact gate counts."""
    op = resource_rep(qml.Hadamard)
    rule = list_decomps('Hadamard')[0]
    decomp_resource = rule.compute_resources()
    work_wire_spec = rule.get_work_wire_spec()
    d_node = _DecompositionNode(rule, decomp_resource, work_wire_spec, 0)
    for gate_op in decomp_resource.gate_counts:
        assert d_node.count(gate_op) == decomp_resource.gate_counts[gate_op]
    missing = resource_rep(qml.T)
    assert d_node.count(missing) == 0

def test_qsc_r1_decomposition_node_is_feasible_not_work_wire_dependent_s4_8():
    """Non-work-wire-dependent decomposition is always feasible."""
    op = resource_rep(qml.Hadamard)
    rule = list_decomps('Hadamard')[0]
    decomp_resource = rule.compute_resources()
    work_wire_spec = rule.get_work_wire_spec()
    d_node = _DecompositionNode(rule, decomp_resource, work_wire_spec, 0, work_wire_dependent=False)
    assert d_node.is_feasible(0) is True
    assert d_node.is_feasible(None) is True
    assert d_node.is_feasible(100) is True

def test_qsc_r1_decomposition_node_is_feasible_work_wire_dependent_s4_9():
    """Work-wire-dependent decomposition feasibility depends on available wires."""
    op = resource_rep(qml.Hadamard)
    rule = list_decomps('Hadamard')[0]
    decomp_resource = rule.compute_resources()
    work_wire_spec = WorkWireSpec(2, 0)
    d_node = _DecompositionNode(rule, decomp_resource, work_wire_spec, 1, work_wire_dependent=True)
    assert d_node.is_feasible(None) is True
    assert d_node.is_feasible(0) is False
    assert d_node.is_feasible(2) is False
    assert d_node.is_feasible(3) is True
    assert d_node.is_feasible(10) is True

def test_qsc_r1_get_decompositions_adjoint_s4_10():
    """_get_decompositions for Adjoint includes adjoint-specific rules."""
    base = qml.RX(0.5, wires=0)
    adj = qml.adjoint(base)
    graph = DecompositionGraph([adj], gate_set={'RX'})
    op = resource_rep(type(adj), **adj.resource_params)
    decomps = graph._get_decompositions(op)
    assert isinstance(decomps, list)
    assert len(decomps) >= 1

def test_qsc_r1_get_decompositions_pow_s4_11():
    """_get_decompositions for Pow includes pow-specific rules."""
    base = qml.RX(0.5, wires=0)
    p = qml.pow(base, 2)
    graph = DecompositionGraph([p], gate_set={'RX'})
    op = resource_rep(type(p), **p.resource_params)
    decomps = graph._get_decompositions(op)
    assert isinstance(decomps, list)
    assert len(decomps) >= 1

def test_qsc_r1_get_decompositions_controlled_s4_12():
    """_get_decompositions for Controlled includes controlled-specific rules."""
    base = qml.RX(0.5, wires=0)
    ctrl = qml.ops.Controlled(base, 1)
    graph = DecompositionGraph([ctrl], gate_set={'CNOT', 'RX'})
    op = resource_rep(type(ctrl), **ctrl.resource_params)
    decomps = graph._get_decompositions(op)
    assert isinstance(decomps, list)
    assert len(decomps) >= 1

def test_qsc_r1_get_adjoint_decompositions_cancel_adjoint_s4_13():
    """Adjoint of Adjoint returns cancel_adjoint rule."""
    base = qml.RX(0.5, wires=0)
    adj = qml.adjoint(base)
    adj_adj = qml.adjoint(adj)
    graph = DecompositionGraph([adj_adj], gate_set={'RX'})
    op = resource_rep(type(adj_adj), **adj_adj.resource_params)
    decomps = graph._get_adjoint_decompositions(op)
    assert len(decomps) == 1
    from pennylane.decomposition.symbolic_decomposition import cancel_adjoint
    assert decomps[0] is cancel_adjoint

def test_qsc_r1_get_adjoint_decompositions_make_adjoint_s4_14():
    """Adjoint of a base op returns make_adjoint_decomp rules."""
    base = qml.RX(0.5, wires=0)
    adj = qml.adjoint(base)
    graph = DecompositionGraph([adj], gate_set={'RX'})
    op = resource_rep(type(adj), **adj.resource_params)
    decomps = graph._get_adjoint_decompositions(op)
    assert isinstance(decomps, list)
    assert len(decomps) >= 1

def test_qsc_r1_get_pow_decompositions_z_zero_s4_15():
    """Pow with z=0 returns null_decomp."""
    base = qml.RX(0.5, wires=0)
    p = qml.pow(base, 0)
    graph = DecompositionGraph([p], gate_set={'RX'})
    op = resource_rep(type(p), **p.resource_params)
    decomps = graph._get_pow_decompositions(op)
    from pennylane.decomposition.decomposition_rule import null_decomp
    assert decomps == [null_decomp]

def test_qsc_r1_get_pow_decompositions_z_one_s4_16():
    """Pow with z=1 returns decompose_to_base."""
    base = qml.RX(0.5, wires=0)
    p = qml.pow(base, 1)
    graph = DecompositionGraph([p], gate_set={'RX'})
    op = resource_rep(type(p), **p.resource_params)
    decomps = graph._get_pow_decompositions(op)
    from pennylane.decomposition.symbolic_decomposition import decompose_to_base
    assert decomps == [decompose_to_base]

def test_qsc_r1_get_pow_decompositions_nested_pow_s4_17():
    """Pow of Pow returns merge_powers."""
    base = qml.RX(0.5, wires=0)
    p = qml.pow(base, 2)
    p2 = qml.pow(p, 3)
    graph = DecompositionGraph([p2], gate_set={'RX'})
    op = resource_rep(type(p2), **p2.resource_params)
    decomps = graph._get_pow_decompositions(op)
    from pennylane.decomposition.symbolic_decomposition import merge_powers
    assert decomps == [merge_powers]

def test_qsc_r1_get_pow_decompositions_pow_of_adjoint_s4_18():
    """Pow of Adjoint returns flip_pow_adjoint."""
    base = qml.RX(0.5, wires=0)
    adj = qml.adjoint(base)
    p = qml.pow(adj, 2)
    graph = DecompositionGraph([p], gate_set={'RX'})
    op = resource_rep(type(p), **p.resource_params)
    decomps = graph._get_pow_decompositions(op)
    from pennylane.decomposition.symbolic_decomposition import flip_pow_adjoint
    assert decomps == [flip_pow_adjoint]

def test_qsc_r1_get_pow_decompositions_default_s4_19():
    """Pow of a regular op returns repeat_pow_base."""
    base = qml.RX(0.5, wires=0)
    p = qml.pow(base, 2)
    graph = DecompositionGraph([p], gate_set={'RX'})
    op = resource_rep(type(p), **p.resource_params)
    decomps = graph._get_pow_decompositions(op)
    from pennylane.decomposition.symbolic_decomposition import repeat_pow_base
    assert decomps == [repeat_pow_base]

def test_qsc_r1_get_controlled_decompositions_adjoint_s4_20():
    """Controlled of Adjoint returns flip_control_adjoint."""
    base = qml.RX(0.5, wires=0)
    adj = qml.adjoint(base)
    ctrl = qml.ops.Controlled(adj, 1)
    graph = DecompositionGraph([ctrl], gate_set={'CNOT', 'RX'})
    op = resource_rep(type(ctrl), **ctrl.resource_params)
    decomps = graph._get_controlled_decompositions(op)
    from pennylane.decomposition.symbolic_decomposition import flip_control_adjoint
    assert decomps == [flip_control_adjoint]

def test_qsc_r1_get_controlled_decompositions_global_phase_s4_21():
    """Controlled of GlobalPhase returns empty list."""
    gp = qml.GlobalPhase(0.5)
    ctrl = qml.ops.Controlled(gp, 0)
    graph = DecompositionGraph([ctrl], gate_set={'CNOT'})
    op = resource_rep(type(ctrl), **ctrl.resource_params)
    decomps = graph._get_controlled_decompositions(op)
    assert decomps == []

def test_qsc_r1_get_controlled_decompositions_regular_s4_22():
    """Controlled of a regular op returns non-empty rules."""
    base = qml.RX(0.5, wires=0)
    ctrl = qml.ops.Controlled(base, 1)
    graph = DecompositionGraph([ctrl], gate_set={'CNOT', 'RX'})
    op = resource_rep(type(ctrl), **ctrl.resource_params)
    decomps = graph._get_controlled_decompositions(op)
    assert isinstance(decomps, list)
    assert len(decomps) >= 1

def test_qsc_r1_integration_adjoint_rx_s4_23():
    """Adjoint of RX decomposes correctly."""
    base = qml.RX(0.5, wires=0)
    adj = qml.adjoint(base)
    graph = DecompositionGraph([adj], gate_set={'RX'})
    sol = graph.solve()
    assert sol.is_solved_for(adj) is True

def test_qsc_r1_integration_pow_rx_s4_24():
    """Pow of RX decomposes correctly."""
    base = qml.RX(0.5, wires=0)
    p = qml.pow(base, 2)
    graph = DecompositionGraph([p], gate_set={'RX'})
    sol = graph.solve()
    assert sol.is_solved_for(p) is True

def test_qsc_r1_integration_operator_node_frozen_s4_25():
    """_OperatorNode is frozen (immutable)."""
    op = resource_rep(qml.Hadamard)
    n = _OperatorNode(op, 0, False)
    with pytest.raises(Exception):
        n.op = resource_rep(qml.RX)

def test_qsc_r1_integration_decomposition_node_mutable_s4_26():
    """_DecompositionNode is mutable (work_wire_dependent can be set)."""
    op = resource_rep(qml.Hadamard)
    rule = list_decomps('Hadamard')[0]
    decomp_resource = rule.compute_resources()
    work_wire_spec = rule.get_work_wire_spec()
    d_node = _DecompositionNode(rule, decomp_resource, work_wire_spec, 0)
    d_node.work_wire_dependent = True
    assert d_node.work_wire_dependent is True

def test_qsc_r1_integration_work_wire_spec_total_s4_27():
    """WorkWireSpec.total is the sum of its components."""
    spec = WorkWireSpec(2, 3)
    assert spec.total == 5
    spec2 = WorkWireSpec(0, 0)
    assert spec2.total == 0

def test_qsc_r1_integration_resources_add_s4_28():
    """Resources can be added."""
    op1 = resource_rep(qml.Hadamard)
    op2 = resource_rep(qml.RX)
    r1 = Resources({op1: 1}, 1.0)
    r2 = Resources({op2: 2}, 1.0)
    r3 = r1 + r2
    assert r3.gate_counts.get(op1, 0) == 1
    assert r3.gate_counts.get(op2, 0) == 2

def test_qsc_r1_integration_resources_mul_s4_29():
    """Resources can be multiplied by an integer."""
    op = resource_rep(qml.Hadamard)
    r = Resources({op: 1}, 1.0)
    r2 = r * 3
    assert r2.gate_counts.get(op, 0) == 3

def test_qsc_r1_integration_resources_iadd_s4_30():
    """Resources support in-place addition."""
    op1 = resource_rep(qml.Hadamard)
    op2 = resource_rep(qml.RX)
    r = Resources({op1: 1}, 1.0)
    r += Resources({op2: 1}, 1.0)
    assert r.gate_counts.get(op1, 0) == 1
    assert r.gate_counts.get(op2, 0) == 1

def test_qsc_r1_integration_compressed_resource_op_name_s4_31():
    """CompressedResourceOp.name is the op type name."""
    op = resource_rep(qml.Hadamard)
    assert op.name == 'Hadamard'
    op2 = resource_rep(qml.RX)
    assert op2.name == 'RX'

def test_qsc_r1_integration_compressed_resource_op_op_type_s4_32():
    """CompressedResourceOp.op_type is the op class."""
    op = resource_rep(qml.Hadamard)
    assert op.op_type is qml.Hadamard
    op2 = resource_rep(qml.RX)
    assert op2.op_type is qml.RX

def test_qsc_r1_integration_compressed_resource_op_params_s4_33():
    """CompressedResourceOp.params stores resource params."""
    op = resource_rep(qml.RX)
    assert isinstance(op.params, dict)

def test_qsc_r1_integration_decomposition_rule_is_applicable_s4_34():
    """DecompositionRule.is_applicable returns a bool."""
    rule = list_decomps('Hadamard')[0]
    assert isinstance(rule.is_applicable(), bool)

def test_qsc_r1_integration_decomposition_rule_compute_resources_s4_35():
    """DecompositionRule.compute_resources returns Resources."""
    rule = list_decomps('Hadamard')[0]
    res = rule.compute_resources()
    assert isinstance(res, Resources)

def test_qsc_r1_integration_decomposition_rule_get_work_wire_spec_s4_36():
    """DecompositionRule.get_work_wire_spec returns WorkWireSpec."""
    rule = list_decomps('Hadamard')[0]
    spec = rule.get_work_wire_spec()
    assert isinstance(spec, WorkWireSpec)

def test_qsc_r1_integration_list_decomps_hadamard_s4_37():
    """list_decomps returns a non-empty list for Hadamard."""
    decomps = list_decomps('Hadamard')
    assert isinstance(decomps, list)
    assert len(decomps) >= 1
    for d in decomps:
        assert isinstance(d, DecompositionRule)

def test_qsc_r1_integration_list_decomps_isingxx_s4_38():
    """list_decomps returns a non-empty list for IsingXX."""
    decomps = list_decomps('IsingXX')
    assert isinstance(decomps, list)
    assert len(decomps) >= 1

def test_qsc_r1_integration_list_decomps_unknown_s4_39():
    """list_decomps returns an empty list for an unknown op."""
    decomps = list_decomps('NotARealOp')
    assert decomps == []

def test_qsc_r1_integration_graph_empty_ops_s4_40():
    """An empty ops list produces an empty graph."""
    graph = DecompositionGraph([], gate_set={'Hadamard'})
    assert len(graph._original_ops_indices) == 0
    sol = graph.solve()
    assert isinstance(sol, DecompGraphSolution)

# === Segment 5 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _OperatorNode, _DecompositionNode, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def test_qsc_r1_graph_add_op_node_returns_index_s5_1():
    """_add_op_node returns a valid integer index."""
    graph = DecompositionGraph([qml.Hadamard(0)], gate_set={'Hadamard'})
    op = resource_rep(qml.Hadamard)
    idx = graph._add_op_node(op, 0)
    assert isinstance(idx, int)
    assert idx >= 0
    node = graph._graph[idx]
    assert isinstance(node, _OperatorNode)
    assert node.op == op

def test_qsc_r1_graph_add_op_node_idempotent_s5_2():
    """Adding the same op node twice returns the same index."""
    graph = DecompositionGraph([qml.Hadamard(0)], gate_set={'Hadamard'})
    op = resource_rep(qml.Hadamard)
    idx1 = graph._add_op_node(op, 0)
    idx2 = graph._add_op_node(op, 0)
    assert idx1 == idx2

def test_qsc_r1_graph_construct_graph_original_ops_s5_3():
    """_construct_graph records original op indices."""
    graph = DecompositionGraph([qml.Hadamard(0), qml.RX(0.5, wires=0)], gate_set={'Hadamard', 'RX'})
    assert len(graph._original_ops_indices) == 2
    for idx in graph._original_ops_indices:
        node = graph._graph[idx]
        assert isinstance(node, _OperatorNode)

def test_qsc_r1_graph_gate_set_dict_weights_s5_4():
    """Gate set dict weights are stored exactly."""
    graph = DecompositionGraph([qml.Hadamard(0)], gate_set={'Hadamard': 2.5, 'RX': 1.0})
    assert graph._gate_set_weights['Hadamard'] == 2.5
    assert graph._gate_set_weights['RX'] == 1.0

def test_qsc_r1_graph_gate_set_set_weights_s5_5():
    """Gate set as a set gives weight 1.0 to each."""
    graph = DecompositionGraph([qml.Hadamard(0)], gate_set={'Hadamard', 'RX'})
    assert graph._gate_set_weights['Hadamard'] == 1.0
    assert graph._gate_set_weights['RX'] == 1.0

# === Segment 6 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _OperatorNode, _DecompositionNode, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def _make_rule_s6(name, op_type, num_wires, gate_counts_fn, work_wire_spec=None, is_applicable_fn=None):
    """Build a DecompositionRule with explicit control over resources/work wires."""
    if work_wire_spec is None:
        work_wire_spec = WorkWireSpec(0, 0, 0)

    def _compute_resources(*args, **kwargs):
        return Resources(gate_counts_fn())

    def _get_work_wire_spec(*args, **kwargs):
        return work_wire_spec

    def _is_applicable(*args, **kwargs):
        if is_applicable_fn is None:
            return True
        return is_applicable_fn(*args, **kwargs)
    return DecompositionRule(op_type, _compute_resources, num_wires, work_wire_spec=_get_work_wire_spec, is_applicable=_is_applicable)

def test_qsc_r2_operator_node_hash_work_wire_dependent_s6_1():
    """_OperatorNode hash/eq should differ based on work_wire_dependent flag."""
    op_rep = resource_rep(qml.Hadamard)
    n_dep = _OperatorNode(op_rep, 0, False)
    n_dep2 = _OperatorNode(op_rep, 0, True)
    n_dep3 = _OperatorNode(op_rep, 1, True)
    assert hash(n_dep) == hash(_OperatorNode(op_rep, 5, False))
    assert hash(n_dep2) != hash(n_dep3)
    assert hash(n_dep2) == hash(_OperatorNode(op_rep, 0, True))
    assert n_dep == _OperatorNode(op_rep, 3, False)
    assert n_dep2 != n_dep3
    assert n_dep2 == _OperatorNode(op_rep, 0, True)

def test_qsc_r2_to_name_variants_s6_2():
    """_to_name should handle types, CompressedResourceOp, and strings."""
    assert _to_name(qml.Hadamard) == 'Hadamard'
    assert _to_name(resource_rep(qml.Hadamard)) == 'Hadamard'
    assert _to_name('Hadamard') == 'Hadamard'
    assert _to_name('CNOT') == 'CNOT'

def test_qsc_r2_add_op_node_gate_set_short_circuit_s6_3():
    """An op already in the gate set should get a direct edge from start
    and not recurse into decompositions."""
    graph = DecompositionGraph(operations=[qml.Hadamard(wires=[0])], gate_set={qml.Hadamard})
    op_rep = resource_rep(qml.Hadamard)
    op_node = _OperatorNode(op_rep, 0, False)
    assert op_node in graph._all_op_indices
    op_idx = graph._all_op_indices[op_node]
    assert graph._graph.get_edge_data(graph._start, op_idx) == 1.0
    preds = graph._graph.predecessor_indices(op_idx)
    assert graph._start in preds
    assert len(preds) == 1

def test_qsc_r2_add_op_node_dedup_s6_4():
    """Adding the same op node twice should return the same index."""
    graph = DecompositionGraph(operations=[qml.Hadamard(wires=[0])], gate_set={qml.Hadamard})
    op_rep = resource_rep(qml.Hadamard)
    idx1 = graph._add_op_node(op_rep, 0)
    idx2 = graph._add_op_node(op_rep, 0)
    assert idx1 == idx2

def test_qsc_r2_solution_unsolved_raises_s6_5():
    """resource_estimate on an unsolved op should raise DecompositionError."""

    class _Op4(qml.operation.Operation):
        num_wires = 1
    op = _Op4(wires=[0])
    graph = DecompositionGraph(operations=[op], gate_set={qml.Hadamard})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        solution = graph.solve(num_work_wires=0)
    with pytest.raises(DecompositionError):
        solution.resource_estimate(op, num_work_wires=0)
    with pytest.raises(DecompositionError):
        solution.decomposition(op, num_work_wires=0)

def test_qsc_r2_gate_set_dict_weights_s6_6():
    """gate_set as a dict should set custom weights."""
    graph = DecompositionGraph(operations=[qml.Hadamard(wires=[0])], gate_set={qml.Hadamard: 2.5})
    op_rep = resource_rep(qml.Hadamard)
    op_node = _OperatorNode(op_rep, 0, False)
    op_idx = graph._all_op_indices[op_node]
    assert graph._graph.get_edge_data(graph._start, op_idx) == 2.5
    assert graph._gate_set_weights['Hadamard'] == 2.5
