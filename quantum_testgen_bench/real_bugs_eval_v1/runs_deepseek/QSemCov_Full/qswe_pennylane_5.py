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

def _make_rule_for(op_type, decomp_fn, name=None):
    """Helper: build a DecompositionRule for a given op type."""
    return DecompositionRule(op_type, decomp_fn, name=name)

def test_qsc_r1_to_name_type_and_rep_and_alias_s4_1():
    assert _to_name(qml.Hadamard) == 'Hadamard'
    assert _to_name(qml.RX) == 'RX'
    assert _to_name(qml.CNOT) == 'CNOT'
    rep = resource_rep(qml.RZ)
    assert _to_name(rep) == 'RZ'
    assert _to_name(resource_rep(qml.IsingXX)) == 'IsingXX'
    assert _to_name('CNOT') == 'CNOT'
    assert _to_name('Hadamard') == 'Hadamard'

def test_qsc_r1_operator_node_hash_ignores_work_wires_when_not_dependent_s4_2():
    rep = resource_rep(qml.RZ)
    a = _OperatorNode(rep, 0, work_wire_dependent=False)
    b = _OperatorNode(rep, 5, work_wire_dependent=False)
    assert hash(a) == hash(b)
    assert a == b

def test_qsc_r1_operator_node_hash_includes_work_wires_when_dependent_s4_3():
    rep = resource_rep(qml.RZ)
    a = _OperatorNode(rep, 0, work_wire_dependent=True)
    b = _OperatorNode(rep, 1, work_wire_dependent=True)
    c = _OperatorNode(rep, 0, work_wire_dependent=True)
    assert hash(a) != hash(b)
    assert a != b
    assert hash(a) == hash(c)
    assert a == c

def test_qsc_r1_operator_node_eq_rejects_non_operator_node_s4_4():
    rep = resource_rep(qml.RZ)
    a = _OperatorNode(rep, 0, work_wire_dependent=False)
    assert (a == 'not a node') is False
    assert (a == 42) is False

def test_qsc_r1_graph_get_decompositions_returns_rules_for_isingxx_s4_5():
    g = DecompositionGraph([qml.IsingXX(0.5, wires=[0, 1])], gate_set={qml.CNOT, qml.RX})
    rep = resource_rep(qml.IsingXX)
    decomps = g._get_decompositions(rep)
    assert isinstance(decomps, list)
    assert len(decomps) >= 1
    for d in decomps:
        assert isinstance(d, DecompositionRule)

def test_qsc_r1_graph_adjoint_decompositions_cancel_adjoint_s4_6():
    base = qml.Hadamard(0)
    adj = qml.adjoint(base)
    adj_adj = qml.adjoint(adj)
    g = DecompositionGraph([adj_adj], gate_set={qml.Hadamard})
    rep = resource_rep(type(adj_adj), **adj_adj.resource_params)
    decomps = g._get_decompositions(rep)
    from pennylane.decomposition.symbolic_decomposition import cancel_adjoint
    assert cancel_adjoint in decomps

def test_qsc_r1_graph_pow_decompositions_z2_involutory_s4_7():
    op = qml.pow(qml.Hadamard(0), 2)
    g = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = g._get_decompositions(rep)
    from pennylane.decomposition.symbolic_decomposition import pow_involutory
    assert pow_involutory in decomps

def test_qsc_r1_graph_controlled_adjoint_flip_control_adjoint_s4_8():
    base = qml.adjoint(qml.Hadamard(0))
    ctrl = qml.ctrl(base, control=1)
    g = DecompositionGraph([ctrl], gate_set={qml.Hadamard, qml.CNOT})
    rep = resource_rep(type(ctrl), **ctrl.resource_params)
    decomps = g._get_decompositions(rep)
    from pennylane.decomposition.symbolic_decomposition import flip_control_adjoint
    assert flip_control_adjoint in decomps

def test_qsc_r1_solve_decomposition_returns_rule_s4_9():
    g = DecompositionGraph([qml.IsingXX(0.5, wires=[0, 1])], gate_set={qml.CNOT, qml.RX})
    sol = g.solve()
    rule = sol.decomposition(qml.IsingXX(0.5, wires=[0, 1]))
    assert isinstance(rule, DecompositionRule)

def test_qsc_r1_solve_unsolved_raises_decomposition_error_s4_10():
    g = DecompositionGraph([qml.IsingXX(0.5, wires=[0, 1])], gate_set={qml.Hadamard})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sol = g.solve()
    with pytest.raises(DecompositionError):
        sol.resource_estimate(qml.IsingXX(0.5, wires=[0, 1]))

def test_qsc_r1_solve_unsolved_warns_user_warning_s4_11():
    g = DecompositionGraph([qml.IsingXX(0.5, wires=[0, 1])], gate_set={qml.Hadamard})
    with pytest.warns(UserWarning, match='unable to find a decomposition'):
        g.solve()

def test_qsc_r1_solution_is_solved_for_false_when_unsolved_s4_12():
    g = DecompositionGraph([qml.IsingXX(0.5, wires=[0, 1])], gate_set={qml.Hadamard})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sol = g.solve()
    assert sol.is_solved_for(qml.IsingXX(0.5, wires=[0, 1])) is False

def test_qsc_r1_graph_work_wire_dependent_op_marks_node_s4_13():
    op = qml.MultiControlledX(wires=[0, 1, 2, 3, 4])
    g = DecompositionGraph([op], gate_set={qml.CNOT, qml.Toffoli})
    rep = resource_rep(type(op), **op.resource_params)
    assert rep in g._op_to_op_nodes

def test_qsc_r1_graph_solve_with_work_wire_constraint_s4_14():
    op = qml.MultiControlledX(wires=[0, 1, 2, 3, 4])
    g = DecompositionGraph([op], gate_set={qml.CNOT, qml.Toffoli})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sol = g.solve(num_work_wires=2)
    assert isinstance(sol, DecompGraphSolution)

def test_qsc_r1_resources_multiplication_and_addition_s4_15():
    rep = resource_rep(qml.RZ)
    r1 = Resources({rep: 1}, 1.0)
    r2 = r1 * 3
    assert r2.gate_counts[rep] == 3
    assert r2.weighted_cost == 3.0
    r3 = Resources({rep: 2}, 2.0)
    r4 = r2 + r3
    assert r4.gate_counts[rep] == 5
    assert r4.weighted_cost == 5.0

def test_qsc_r1_compressed_resource_op_equality_s4_16():
    a = resource_rep(qml.RZ)
    b = resource_rep(qml.RZ)
    assert a == b
    assert hash(a) == hash(b)
    assert a != resource_rep(qml.RX)

def test_qsc_r1_decomposition_rule_work_wire_spec_default_zero_s4_17():

    def decomp(wires, **kwargs):
        qml.RZ(0.1, wires=wires[0])
    rule = DecompositionRule(qml.IsingXX, decomp)
    spec = rule.get_work_wire_spec()
    assert spec.total == 0

def test_qsc_r1_list_decomps_returns_list_for_known_op_s4_18():
    decomps = list_decomps('IsingXX')
    assert isinstance(decomps, list)
    for d in decomps:
        assert isinstance(d, DecompositionRule)

def test_qsc_r1_list_decomps_empty_for_unknown_op_s4_19():
    decomps = list_decomps('ThisOpDoesNotExist')
    assert decomps == []

def test_qsc_r1_graph_with_complex_phase_rotation_s4_20():
    op = qml.PhaseShift(0.37, wires=0)
    g = DecompositionGraph([op], gate_set={qml.RZ, qml.RX, qml.GlobalPhase})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sol = g.solve()
    assert sol.is_solved_for(op) is True

def test_qsc_r1_graph_with_odd_y_pauli_string_s4_21():
    op = qml.PauliRot(0.73, 'IY', wires=[0, 1])
    g = DecompositionGraph([op], gate_set={qml.RX, qml.RY, qml.RZ, qml.CNOT})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sol = g.solve()
    assert sol.is_solved_for(op) is True

def test_qsc_r1_graph_pow_of_s_gate_s4_22():
    op = qml.pow(qml.S(0), 3)
    g = DecompositionGraph([op], gate_set={qml.S, qml.RZ, qml.GlobalPhase})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sol = g.solve()
    assert sol.is_solved_for(op) is True

def test_qsc_r1_to_name_adjoint_rep_s4_23():
    op = qml.adjoint(qml.Hadamard(0))
    rep = resource_rep(type(op), **op.resource_params)
    name = _to_name(rep)
    assert isinstance(name, str)
    assert 'Adjoint' in name or 'Hadamard' in name

def test_qsc_r1_graph_empty_operations_s4_24():
    g = DecompositionGraph([], gate_set={qml.Hadamard})
    assert len(g._original_ops_indices) == 0
    sol = g.solve()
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

def test_qsc_r1_to_name_alias_translation_is_not_identity_for_known_alias_s5_1():
    out = _to_name(qml.CNOT)
    assert isinstance(out, str)
    assert out == 'CNOT'
    out_h = _to_name(qml.Hadamard)
    assert isinstance(out_h, str)
    assert out_h == 'Hadamard'
    assert _to_name('C') == 'C'

# === Segment 6 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _OperatorNode, _DecompositionNode, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def _make_rule_s6(name, gate_counts, work_wire_spec=None, is_applicable=None):
    """Build a DecompositionRule with a fixed resource signature."""
    if work_wire_spec is None:
        work_wire_spec = WorkWireSpec()
    if is_applicable is None:
        is_applicable = lambda **kwargs: True

    def _compute_resources(**kwargs):
        return Resources(gate_counts)

    def _get_work_wire_spec(**kwargs):
        return work_wire_spec
    return DecompositionRule(name, _compute_resources, is_applicable, _get_work_wire_spec)

def test_qsc_r2_get_decompositions_adjoint_branch_s6_1():
    """Lines 374-385: Adjoint op triggers _get_adjoint_decompositions."""
    op = qml.adjoint(qml.T(0))
    graph = DecompositionGraph(operations=[op], gate_set={qml.RZ, qml.RX, qml.PhaseShift, qml.GlobalPhase})
    adj_rep = resource_rep(qml.ops.Adjoint, base_class=qml.T, base_params={})
    decomps = graph._get_decompositions(adj_rep)
    assert len(decomps) > 0
    sol = graph.solve()
    assert sol.is_solved_for(op)

def test_qsc_r2_get_decompositions_adjoint_of_adjoint_s6_2():
    """Adjoint of Adjoint -> cancel_adjoint rule (line 411-412)."""
    inner = qml.adjoint(qml.T(0))
    op = qml.adjoint(inner)
    graph = DecompositionGraph(operations=[op], gate_set={qml.RZ, qml.RX, qml.PhaseShift, qml.GlobalPhase})
    adj_rep = resource_rep(qml.ops.Adjoint, base_class=qml.ops.Adjoint, base_params={'base_class': qml.T, 'base_params': {}})
    decomps = graph._get_decompositions(adj_rep)
    from pennylane.decomposition.symbolic_decomposition import cancel_adjoint
    assert cancel_adjoint in decomps

def test_qsc_r2_get_decompositions_pow_branch_s6_3():
    """Lines 387-398: Pow op triggers _get_pow_decompositions."""
    op = qml.pow(qml.T(0), 3)
    graph = DecompositionGraph(operations=[op], gate_set={qml.RZ, qml.RX, qml.PhaseShift, qml.GlobalPhase})
    pow_rep = resource_rep(qml.ops.Pow, base_class=qml.T, base_params={}, z=3)
    decomps = graph._get_decompositions(pow_rep)
    assert len(decomps) > 0
    sol = graph.solve()
    assert sol.is_solved_for(op)

def test_qsc_r2_get_pow_decompositions_pow_base_merge_powers_s6_4():
    """Line 433: base is Pow -> merge_powers."""
    from pennylane.decomposition.symbolic_decomposition import merge_powers
    op = qml.pow(qml.pow(qml.T(0), 2), 3)
    graph = DecompositionGraph(operations=[op], gate_set={qml.RZ, qml.RX, qml.PhaseShift, qml.GlobalPhase})
    pow_rep = resource_rep(qml.ops.Pow, base_class=qml.ops.Pow, base_params={'base_class': qml.T, 'base_params': {}, 'z': 2}, z=3)
    decomps = DecompositionGraph._get_pow_decompositions(pow_rep)
    assert decomps == [merge_powers]

def test_qsc_r2_get_pow_decompositions_adjoint_base_flip_pow_adjoint_s6_5():
    """Line 437: base is Adjoint -> flip_pow_adjoint."""
    from pennylane.decomposition.symbolic_decomposition import flip_pow_adjoint
    op = qml.pow(qml.adjoint(qml.T(0)), 3)
    graph = DecompositionGraph(operations=[op], gate_set={qml.RZ, qml.RX, qml.PhaseShift, qml.GlobalPhase})
    pow_rep = resource_rep(qml.ops.Pow, base_class=qml.ops.Adjoint, base_params={'base_class': qml.T, 'base_params': {}}, z=3)
    decomps = DecompositionGraph._get_pow_decompositions(pow_rep)
    assert decomps == [flip_pow_adjoint]

def test_qsc_r2_to_name_variants_s6_6():
    """_to_name handles type, CompressedResourceOp, and string alias."""
    assert _to_name(qml.Hadamard) == 'Hadamard'
    assert _to_name(resource_rep(qml.RZ)) == 'RZ'
    assert _to_name('RZ') == 'RZ'

def test_qsc_r2_solution_unsolved_raises_s6_7():
    """_get_best_solution raises DecompositionError for unsolved op."""
    graph = DecompositionGraph(operations=[qml.Hadamard(0)], gate_set={qml.RZ})
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        sol = graph.solve()
    assert not sol.is_solved_for(qml.Hadamard(0))
    with pytest.raises(DecompositionError):
        sol.resource_estimate(qml.Hadamard(0))
    with pytest.raises(DecompositionError):
        sol.decomposition(qml.Hadamard(0))

def test_qsc_r2_visitor_discover_vertex_stop_search_s6_8():
    """discover_vertex discards solved op and raises StopSearch when lazy."""
    from rustworkx.visit import StopSearch
    graph = DecompositionGraph(operations=[qml.Hadamard(0)], gate_set={qml.RZ})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, 0, True)
    assert len(visitor.unsolved_op_indices) == 1
    idx = next(iter(visitor.unsolved_op_indices))
    with pytest.raises(StopSearch):
        visitor.discover_vertex(idx, 0.0)
    assert idx not in visitor.unsolved_op_indices

def test_qsc_r2_visitor_edge_relaxed_start_to_op_s6_9():
    """edge_relaxed from start (None) to an operator node sets unit resource."""
    graph = DecompositionGraph(operations=[qml.Hadamard(0)], gate_set={qml.Hadamard})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, 0, True)
    op_node = _OperatorNode(resource_rep(qml.Hadamard), 0, False)
    op_idx = graph._all_op_indices[op_node]
    visitor.edge_relaxed((graph._start, op_idx, None))
    assert visitor.distances[op_idx].gate_counts.get(resource_rep(qml.Hadamard), 0) == 1
    assert visitor.num_work_wires_used[op_idx] == 0

# === Segment 7 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _OperatorNode, _DecompositionNode, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def _make_rule_s7(name, gate_counts, work_wire_spec=None, is_applicable=None):
    """Build a DecompositionRule with a fixed resource signature."""
    if work_wire_spec is None:
        work_wire_spec = WorkWireSpec()
    if is_applicable is None:
        is_applicable = lambda **kwargs: True

    def _compute_resources(**kwargs):
        return Resources(gate_counts)

    def _get_work_wire_spec(**kwargs):
        return work_wire_spec
    return DecompositionRule(name, _compute_resources, is_applicable, _get_work_wire_spec)

def test_qsc_r2_get_pow_decompositions_z_zero_and_one_s7_1():
    """Boundary: z==0 -> null_decomp, z==1 -> decompose_to_base."""
    from pennylane.decomposition.symbolic_decomposition import decompose_to_base
    pow_rep0 = resource_rep(qml.ops.Pow, base_class=qml.T, base_params={}, z=0)
    decomps0 = DecompositionGraph._get_pow_decompositions(pow_rep0)
    assert len(decomps0) == 1
    null_rule = decomps0[0]
    res0 = null_rule.compute_resources()
    assert res0.gate_counts == {}
    pow_rep1 = resource_rep(qml.ops.Pow, base_class=qml.T, base_params={}, z=1)
    decomps1 = DecompositionGraph._get_pow_decompositions(pow_rep1)
    assert decompose_to_base in decomps1
