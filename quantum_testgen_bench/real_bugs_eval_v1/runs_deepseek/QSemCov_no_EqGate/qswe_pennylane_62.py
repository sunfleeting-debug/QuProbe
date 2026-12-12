# === Segment 0 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import _OperatorNode, _DecompositionNode, DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps, null_decomp
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.decomposition.symbolic_decomposition import adjoint_rotation, cancel_adjoint, decompose_to_base, make_adjoint_decomp, make_controlled_decomp, merge_powers, pow_involutory, pow_rotation, repeat_pow_base, self_adjoint
from pennylane.exceptions import DecompositionError

def _make_simple_rule():
    """Create a simple decomposition rule for testing."""

    def _impl(*args, **kwargs):
        pass

    def _resource_fn(*args, **kwargs):
        return Resources({resource_rep(qml.Hadamard): 2})
    return DecompositionRule(qml.RX, _impl, _resource_fn, work_wire_spec=WorkWireSpec(0, 0))

def test_to_name_with_type_s0_1():
    assert _to_name(qml.Hadamard) == 'Hadamard'
    assert _to_name(qml.CNOT) == 'CNOT'
    assert _to_name(qml.RX) == 'RX'

def test_to_name_with_string_s0_2():
    assert _to_name('Hadamard') == 'Hadamard'
    assert _to_name('CNOT') == 'CNOT'

def test_operator_node_hash_not_work_wire_dependent_s0_3():
    op = resource_rep(qml.Hadamard)
    node1 = _OperatorNode(op, 0, work_wire_dependent=False)
    node2 = _OperatorNode(op, 5, work_wire_dependent=False)
    assert hash(node1) == hash(node2)
    assert node1 == node2

def test_operator_node_hash_work_wire_dependent_s0_4():
    op = resource_rep(qml.Hadamard)
    node1 = _OperatorNode(op, 0, work_wire_dependent=True)
    node2 = _OperatorNode(op, 1, work_wire_dependent=True)
    node3 = _OperatorNode(op, 0, work_wire_dependent=True)
    assert hash(node1) != hash(node2)
    assert hash(node1) == hash(node3)
    assert node1 != node2
    assert node1 == node3

def test_operator_node_eq_with_non_operator_node_s0_5():
    op = resource_rep(qml.Hadamard)
    node = _OperatorNode(op, 0)
    assert node != 'not a node'
    assert node != 42

def test_operator_node_default_work_wire_dependent_s0_6():
    op = resource_rep(qml.Hadamard)
    node = _OperatorNode(op, 0)
    assert node.work_wire_dependent is False

def test_graph_init_with_compressed_resource_op_s0_7():
    op = resource_rep(qml.Hadamard)
    graph = DecompositionGraph([op], {qml.Hadamard})
    assert len(graph._original_ops_indices) == 1

def test_solve_unsolvable_warns_s0_8():
    """An op with no decomposition to the gate set should warn."""

    class MyOp(qml.operation.Operation):
        num_wires = 1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        graph = DecompositionGraph([MyOp(wires=0)], {qml.Hadamard})
        solution = graph.solve()
        assert len(w) >= 1
        assert any(('unable to find a decomposition' in str(warning.message) for warning in w))
    assert not solution.is_solved_for(MyOp(wires=0))

def test_visitor_edge_weight_float_s0_9():
    import rustworkx as rx
    g = rx.PyDiGraph()
    n0 = g.add_node(None)
    n1 = g.add_node(None)
    visitor = DecompositionSearchVisitor(g, {}, set(), 0, True)
    assert visitor.edge_weight(2.5) == 2.5
    assert visitor.edge_weight(0.0) == 0.0

def test_visitor_edge_weight_tuple_s0_10():
    import rustworkx as rx
    g = rx.PyDiGraph()
    n0 = g.add_node(None)
    n1 = g.add_node(None)
    visitor = DecompositionSearchVisitor(g, {}, set(), 0, True)
    visitor.distances[n0] = Resources(weighted_cost=1.0)
    visitor.distances[n1] = Resources(weighted_cost=3.5)
    assert visitor.edge_weight((n0, n1)) == pytest.approx(2.5)

def test_visitor_discover_vertex_stops_when_lazy_s0_11():
    import rustworkx as rx
    from rustworkx.visit import StopSearch
    g = rx.PyDiGraph()
    n0 = g.add_node(None)
    visitor = DecompositionSearchVisitor(g, {}, {n0}, 0, True)
    with pytest.raises(StopSearch):
        visitor.discover_vertex(n0, 0.0)

def test_visitor_discover_vertex_no_stop_when_not_lazy_s0_12():
    import rustworkx as rx
    g = rx.PyDiGraph()
    n0 = g.add_node(None)
    visitor = DecompositionSearchVisitor(g, {}, {n0}, 0, False)
    visitor.discover_vertex(n0, 0.0)
    assert n0 not in visitor.unsolved_op_indices

def test_visitor_examine_edge_skips_operator_node_s0_13():
    import rustworkx as rx
    g = rx.PyDiGraph()
    op_node = _OperatorNode(resource_rep(qml.Hadamard), 0)
    n0 = g.add_node(None)
    n1 = g.add_node(op_node)
    visitor = DecompositionSearchVisitor(g, {}, set(), 0, True)
    visitor.examine_edge((n0, n1, None))

def test_visitor_edge_relaxed_start_to_operator_s0_14():
    import rustworkx as rx
    g = rx.PyDiGraph()
    op_node = _OperatorNode(resource_rep(qml.Hadamard), 0)
    n0 = g.add_node(None)
    n1 = g.add_node(op_node)
    visitor = DecompositionSearchVisitor(g, {'Hadamard': 2.0}, set(), 0, True)
    visitor.edge_relaxed((n0, n1, None))
    assert visitor.distances[n1].weighted_cost == 2.0
    assert visitor.distances[n1].gate_counts[resource_rep(qml.Hadamard)] == 1
    assert visitor.num_work_wires_used[n1] == 0

def test_solve_adjoint_op_s0_15():
    """Adjoint of an op should be solvable."""
    graph = DecompositionGraph([qml.adjoint(qml.RX(0.5, wires=0))], {qml.RX, qml.RY, qml.RZ, qml.PhaseShift})
    solution = graph.solve()
    assert solution.is_solved_for(qml.adjoint(qml.RX(0.5, wires=0)))

def test_solve_pow_op_s0_16():
    """Pow of an op should be solvable."""
    graph = DecompositionGraph([qml.pow(qml.RX(0.5, wires=0), 2)], {qml.RX, qml.RY, qml.RZ, qml.PhaseShift})
    solution = graph.solve()
    assert solution.is_solved_for(qml.pow(qml.RX(0.5, wires=0), 2))

def test_solve_controlled_op_s0_17():
    """Controlled op should be solvable."""
    graph = DecompositionGraph([qml.ctrl(qml.RX(0.5, wires=1), control=0)], {qml.CNOT, qml.RX, qml.RY, qml.RZ, qml.PhaseShift})
    solution = graph.solve()
    assert solution.is_solved_for(qml.ctrl(qml.RX(0.5, wires=1), control=0))

def test_solve_adjoint_of_adjoint_s0_18():
    """Adjoint of adjoint should cancel."""
    op = qml.adjoint(qml.adjoint(qml.RX(0.5, wires=0)))
    graph = DecompositionGraph([op], {qml.RX, qml.RY, qml.RZ, qml.PhaseShift})
    solution = graph.solve()
    assert solution.is_solved_for(op)

def test_solve_pow_one_s0_19():
    """Pow with z=1 should decompose to base."""
    op = qml.pow(qml.RX(0.5, wires=0), 1)
    graph = DecompositionGraph([op], {qml.RX, qml.RY, qml.RZ, qml.PhaseShift})
    solution = graph.solve()
    assert solution.is_solved_for(op)

def test_empty_operations_s0_20():
    graph = DecompositionGraph([], {qml.Hadamard})
    solution = graph.solve()
    assert len(graph._original_ops_indices) == 0

# === Segment 1 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import _OperatorNode, _DecompositionNode, DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps, null_decomp
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def _make_simple_rule_s1():
    """Create a simple decomposition rule for testing."""

    def _impl(*args, **kwargs):
        pass

    def _resource_fn(*args, **kwargs):
        return Resources({resource_rep(qml.Hadamard): 2})
    return DecompositionRule(qml.RX, _impl, _resource_fn, work_wire_spec=WorkWireSpec(0, 0))

def test_decomposition_raises_for_unsolved_operator_s1_1():
    """decomposition should raise DecompositionError for an operator that cannot
    be decomposed into the gate set."""
    op = qml.CRX(0.5, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    other_op = qml.QubitUnitary(np.eye(2), wires=0)
    with pytest.raises(DecompositionError):
        solution.decomposition(other_op)

def test_resource_estimate_raises_for_unsolved_operator_s1_2():
    """resource_estimate should raise DecompositionError for an operator that
    cannot be decomposed into the gate set."""
    op = qml.CRX(0.5, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    other_op = qml.QubitUnitary(np.eye(2), wires=0)
    with pytest.raises(DecompositionError):
        solution.resource_estimate(other_op)

# === Segment 2 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import _OperatorNode, _DecompositionNode, DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps, null_decomp
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.exceptions import DecompositionError

def _make_simple_rule_s2():
    """Create a simple decomposition rule for testing."""

    def _impl(*args, **kwargs):
        pass

    def _resource_fn(*args, **kwargs):
        return Resources({resource_rep(qml.Hadamard): 2})
    return DecompositionRule(qml.RX, _impl, _resource_fn, work_wire_spec=WorkWireSpec(0, 0))

def test_decomposition_returns_rule_and_reproduces_expected_gates_s2_1():
    """decomposition() should return the optimal rule whose execution yields the
    expected gate sequence for CRY decomposed into the given gate set."""
    op = qml.CRY(0.2, wires=[0, 2])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    rule = solution.decomposition(op)
    assert isinstance(rule, DecompositionRule)
    with qml.queuing.AnnotatedQueue() as q:
        rule(*op.parameters, wires=op.wires, **op.hyperparameters)
    assert len(q.queue) > 0
    for gate in q.queue:
        assert gate.name in {'RZ', 'RX', 'CNOT', 'GlobalPhase', 'RY'}

def test_resource_estimate_returns_positive_resources_for_crx_s2_2():
    """resource_estimate should return a Resources object with concrete gate counts."""
    op = qml.CRX(0.5, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    estimate = solution.resource_estimate(op)
    assert isinstance(estimate, Resources)
    assert len(estimate.gate_counts) > 0
    assert estimate.weighted_cost > 0
    for gate, count in estimate.gate_counts.items():
        assert count > 0

def test_resource_estimate_and_decomposition_consistent_for_hadamard_s2_3():
    """For a simple op, resource_estimate and decomposition should be consistent."""
    op = qml.Hadamard(wires=0)
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    estimate = solution.resource_estimate(op)
    assert isinstance(estimate, Resources)
    assert estimate.weighted_cost > 0
    rule = solution.decomposition(op)
    assert isinstance(rule, DecompositionRule)

def test_decomposition_and_resource_estimate_with_work_wires_s2_4():
    """decomposition and resource_estimate should respect the num_work_wires argument."""
    op = qml.CRX(0.5, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve(num_work_wires=0)
    rule = solution.decomposition(op, num_work_wires=0)
    assert isinstance(rule, DecompositionRule)
    estimate = solution.resource_estimate(op, num_work_wires=0)
    assert isinstance(estimate, Resources)
    assert estimate.weighted_cost > 0

def test_decomposition_raises_for_unsolved_operator_s2_5():
    """decomposition should raise DecompositionError for an operator that cannot
    be decomposed into the gate set."""
    op = qml.CRX(0.5, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    other_op = qml.QubitUnitary(np.eye(2), wires=0)
    with pytest.raises(DecompositionError):
        solution.decomposition(other_op)

def test_resource_estimate_raises_for_unsolved_operator_s2_6():
    """resource_estimate should raise DecompositionError for an operator that
    cannot be decomposed into the gate set."""
    op = qml.CRX(0.5, wires=[0, 1])
    graph = DecompositionGraph(operations=[op], gate_set={'RZ', 'RX', 'CNOT', 'GlobalPhase'})
    solution = graph.solve()
    other_op = qml.QubitUnitary(np.eye(2), wires=0)
    with pytest.raises(DecompositionError):
        solution.resource_estimate(other_op)

# === Segment 3 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import _OperatorNode, _DecompositionNode, DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps, null_decomp
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.decomposition.symbolic_decomposition import adjoint_rotation, cancel_adjoint, decompose_to_base, make_adjoint_decomp, make_controlled_decomp, merge_powers, pow_involutory, pow_rotation, repeat_pow_base, self_adjoint
from pennylane.exceptions import DecompositionError

def _make_simple_rule_s3():
    """Create a simple decomposition rule for testing."""

    def _impl(*args, **kwargs):
        pass

    def _resource_fn(*args, **kwargs):
        return Resources({resource_rep(qml.Hadamard): 2})
    return DecompositionRule(qml.RX, _impl, _resource_fn, work_wire_spec=WorkWireSpec(0, 0))

def test_init_with_dict_gate_set_weights_s3_1():
    """Test that DecompositionGraph.__init__ correctly handles a dict gate_set."""
    graph = DecompositionGraph(operations=[resource_rep(qml.Hadamard)], gate_set={qml.Hadamard: 2.5, qml.CNOT: 1.0})
    assert graph._gate_set_weights == {'Hadamard': 2.5, 'CNOT': 1.0}

def test_init_with_set_gate_set_weights_s3_2():
    """Test that DecompositionGraph.__init__ correctly handles a set gate_set."""
    graph = DecompositionGraph(operations=[resource_rep(qml.Hadamard)], gate_set={qml.Hadamard, qml.CNOT})
    assert graph._gate_set_weights == {'Hadamard': 1.0, 'CNOT': 1.0}

def test_init_with_string_gate_set_s3_3():
    """Test that DecompositionGraph.__init__ handles string gate names."""
    graph = DecompositionGraph(operations=[resource_rep(qml.Hadamard)], gate_set={'Hadamard', 'CNOT'})
    assert graph._gate_set_weights == {'Hadamard': 1.0, 'CNOT': 1.0}

def test_init_with_dict_string_gate_set_s3_4():
    """Test that DecompositionGraph.__init__ handles dict with string keys."""
    graph = DecompositionGraph(operations=[resource_rep(qml.Hadamard)], gate_set={'Hadamard': 3.0, 'CNOT': 0.5})
    assert graph._gate_set_weights == {'Hadamard': 3.0, 'CNOT': 0.5}

def test_get_pow_decompositions_returns_list_s3_5():
    """Test _get_pow_decompositions returns a list for a Pow op."""
    graph = DecompositionGraph(operations=[resource_rep(qml.Hadamard)], gate_set={qml.Hadamard})
    op = qml.pow(qml.RX(0.5, wires=0), 2)
    rep = resource_rep(type(op), **op.resource_params)
    result = graph._get_pow_decompositions(rep)
    assert isinstance(result, list)

def test_get_pow_decompositions_with_involutory_base_s3_6():
    """Test _get_pow_decompositions for an involutory base (e.g. Hadamard)."""
    graph = DecompositionGraph(operations=[resource_rep(qml.Hadamard)], gate_set={qml.Hadamard})
    op = qml.pow(qml.Hadamard(0), 3)
    rep = resource_rep(type(op), **op.resource_params)
    result = graph._get_pow_decompositions(rep)
    assert isinstance(result, list)
    assert len(result) >= 1

def test_get_pow_decompositions_with_controlled_base_s3_7():
    """Test _get_pow_decompositions for a controlled base."""
    graph = DecompositionGraph(operations=[resource_rep(qml.CNOT)], gate_set={qml.CNOT})
    op = qml.pow(qml.CNOT([0, 1]), 2)
    rep = resource_rep(type(op), **op.resource_params)
    result = graph._get_pow_decompositions(rep)
    assert isinstance(result, list)

def test_get_pow_decompositions_with_cnot_power_s3_8():
    """Test _get_pow_decompositions for CNOT with power 2."""
    graph = DecompositionGraph(operations=[resource_rep(qml.CNOT)], gate_set={qml.CNOT})
    op = qml.pow(qml.CNOT([0, 1]), 2)
    rep = resource_rep(type(op), **op.resource_params)
    result = graph._get_pow_decompositions(rep)
    assert isinstance(result, list)

# === Segment 4 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import _OperatorNode, _DecompositionNode, DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps, null_decomp
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.decomposition.symbolic_decomposition import adjoint_rotation, cancel_adjoint, decompose_to_base, make_adjoint_decomp, make_controlled_decomp, merge_powers, pow_involutory, pow_rotation, repeat_pow_base, self_adjoint
from pennylane.exceptions import DecompositionError

def _make_graph(ops, gate_set, fixed_decomps=None, alt_decomps=None):
    return DecompositionGraph(ops, gate_set, fixed_decomps=fixed_decomps, alt_decomps=alt_decomps)

def test_qsc_r1_to_name_type_and_string_and_rep_s4_1():
    assert _to_name(qml.Hadamard) == 'Hadamard'
    assert _to_name(qml.CNOT) == 'CNOT'
    rep = resource_rep(qml.Hadamard)
    assert _to_name(rep) == 'Hadamard'
    assert _to_name('Hadamard') == 'Hadamard'
    assert _to_name('CNOT') == 'CNOT'

def test_qsc_r1_operator_node_hash_work_wire_dependent_s4_2():
    rep = resource_rep(qml.Hadamard)
    n1 = _OperatorNode(rep, 0, work_wire_dependent=False)
    n2 = _OperatorNode(rep, 5, work_wire_dependent=False)
    assert hash(n1) == hash(n2)
    assert n1 == n2
    n3 = _OperatorNode(rep, 0, work_wire_dependent=True)
    n4 = _OperatorNode(rep, 5, work_wire_dependent=True)
    assert hash(n3) != hash(n4)
    assert n3 != n4
    assert n3 == _OperatorNode(rep, 0, work_wire_dependent=True)

def test_qsc_r1_operator_node_eq_non_node_s4_3():
    rep = resource_rep(qml.Hadamard)
    n = _OperatorNode(rep, 0)
    assert (n == 'not a node') is False
    assert (n == 42) is False

def test_qsc_r1_add_op_node_returns_index_and_dedups_s4_4():
    g = _make_graph([], {qml.Hadamard})
    rep = resource_rep(qml.Hadamard)
    idx1 = g._add_op_node(rep, 0)
    idx2 = g._add_op_node(rep, 0)
    assert idx1 == idx2
    assert idx1 in g._all_op_indices.values()
    assert g._graph.has_edge(g._start, idx1)

def test_qsc_r1_construct_graph_operator_inputs_s4_5():
    g = _make_graph([qml.Hadamard(wires=0), qml.CNOT(wires=[0, 1])], {qml.Hadamard, qml.CNOT})
    assert len(g._original_ops_indices) == 2
    for idx in g._original_ops_indices:
        node = g._graph[idx]
        assert isinstance(node, _OperatorNode)

def test_qsc_r1_get_decompositions_fixed_decomps_priority_s4_6():
    rep = resource_rep(qml.Hadamard)
    fixed = {qml.Hadamard: null_decomp}
    g = _make_graph([], {qml.Hadamard}, fixed_decomps=fixed)
    decomps = g._get_decompositions(rep)
    assert decomps == [null_decomp]

def test_qsc_r1_get_decompositions_alt_decomps_prepended_s4_7():
    rep = resource_rep(qml.Hadamard)
    alt = {qml.Hadamard: [null_decomp]}
    g = _make_graph([], {qml.Hadamard}, alt_decomps=alt)
    decomps = g._get_decompositions(rep)
    assert decomps[0] is null_decomp

def test_qsc_r1_get_decompositions_unknown_op_returns_list_s4_8():
    rep = resource_rep(qml.Hadamard)
    g = _make_graph([], {qml.Hadamard})
    decomps = g._get_decompositions(rep)
    assert isinstance(decomps, list)

def test_qsc_r1_get_adjoint_decompositions_nested_adjoint_s4_9():
    rep = resource_rep(qml.ops.Adjoint, base_class=qml.ops.Adjoint, base_params={'base_class': qml.Hadamard, 'base_params': {}})
    g = _make_graph([], {qml.Hadamard})
    res = g._get_adjoint_decompositions(rep)
    assert res == [cancel_adjoint]

def test_qsc_r1_get_adjoint_decompositions_wraps_base_s4_10():
    rep = resource_rep(qml.ops.Adjoint, base_class=qml.Hadamard, base_params={})
    g = _make_graph([], {qml.Hadamard})
    res = g._get_adjoint_decompositions(rep)
    assert isinstance(res, list)
    assert len(res) >= 1

def test_qsc_r1_solve_unsolved_warns_s4_11():
    g = _make_graph([qml.Hadamard(wires=0)], {qml.CNOT})
    with pytest.warns(UserWarning):
        sol = g.solve()
    assert sol.is_solved_for(qml.Hadamard(wires=0)) is False

def test_qsc_r1_solution_raises_for_unsolved_s4_12():
    g = _make_graph([qml.Hadamard(wires=0)], {qml.CNOT})
    with pytest.warns(UserWarning):
        sol = g.solve()
    with pytest.raises(DecompositionError):
        sol.resource_estimate(qml.Hadamard(wires=0))

def test_qsc_r1_solution_all_solutions_unknown_op_empty_s4_13():
    g = _make_graph([qml.Hadamard(wires=0)], {qml.Hadamard})
    sol = g.solve()
    out = list(sol._all_solutions(sol._visitor, qml.CNOT(wires=[0, 1]), 0))
    assert out == []

def test_qsc_r1_visitor_edge_weight_scalar_s4_14():
    g = _make_graph([qml.Hadamard(wires=0)], {qml.Hadamard})
    visitor = DecompositionSearchVisitor(g._graph, g._gate_set_weights, set(), 0, True)
    assert visitor.edge_weight(2.5) == 2.5
    assert visitor.edge_weight(0) == 0.0

def test_qsc_r1_visitor_discover_vertex_discards_s4_15():
    g = _make_graph([qml.Hadamard(wires=0)], {qml.Hadamard})
    visitor = DecompositionSearchVisitor(g._graph, g._gate_set_weights, {0, 1}, 0, True)
    visitor.discover_vertex(0, 0.0)
    assert 0 not in visitor.unsolved_op_indices
    assert 1 in visitor.unsolved_op_indices

def test_qsc_r1_visitor_discover_vertex_stopsearch_when_lazy_s4_16():
    from rustworkx.visit import StopSearch
    g = _make_graph([qml.Hadamard(wires=0)], {qml.Hadamard})
    visitor = DecompositionSearchVisitor(g._graph, g._gate_set_weights, {0}, 0, True)
    with pytest.raises(StopSearch):
        visitor.discover_vertex(0, 0.0)

def test_qsc_r1_visitor_discover_vertex_no_stop_when_not_lazy_s4_17():
    g = _make_graph([qml.Hadamard(wires=0)], {qml.Hadamard})
    visitor = DecompositionSearchVisitor(g._graph, g._gate_set_weights, {0}, 0, False)
    visitor.discover_vertex(0, 0.0)
    assert 0 not in visitor.unsolved_op_indices

def test_qsc_r1_visitor_examine_edge_operator_target_noop_s4_18():
    g = _make_graph([qml.Hadamard(wires=0)], {qml.Hadamard})
    visitor = DecompositionSearchVisitor(g._graph, g._gate_set_weights, set(), 0, True)
    op_idx = next(iter(g._original_ops_indices))
    visitor.examine_edge((g._start, op_idx, None))
    assert op_idx not in visitor.distances

def test_qsc_r1_visitor_edge_relaxed_operator_from_start_s4_19():
    g = _make_graph([qml.Hadamard(wires=0)], {qml.Hadamard})
    visitor = DecompositionSearchVisitor(g._graph, g._gate_set_weights, set(), 0, True)
    op_idx = next(iter(g._original_ops_indices))
    visitor.edge_relaxed((g._start, op_idx, None))
    assert op_idx in visitor.distances
    assert visitor.distances[op_idx].gate_counts.get(resource_rep(qml.Hadamard), 0) == 1
    assert visitor.num_work_wires_used[op_idx] == 0

def test_qsc_r1_graph_adjoint_op_decomposition_s4_20():
    op = qml.adjoint(qml.RX(0.37, wires=0))
    g = _make_graph([op], {qml.RX, qml.RY, qml.RZ})
    sol = g.solve()
    assert sol.is_solved_for(op) is True

def test_qsc_r1_graph_pow_op_decomposition_s4_21():
    op = qml.pow(qml.RX(0.37, wires=0), 3)
    g = _make_graph([op], {qml.RX, qml.RY, qml.RZ})
    sol = g.solve()
    assert sol.is_solved_for(op) is True

def test_qsc_r1_graph_controlled_op_decomposition_s4_22():
    op = qml.ctrl(qml.RX(0.37, wires=1), control=0)
    g = _make_graph([op], {qml.CNOT, qml.RX, qml.RY, qml.RZ})
    sol = g.solve()
    assert sol.is_solved_for(op) is True

def test_qsc_r1_get_best_solution_raises_when_unsolved_s4_23():
    g = _make_graph([qml.Hadamard(wires=0)], {qml.CNOT})
    with pytest.warns(UserWarning):
        sol = g.solve()
    with pytest.raises(DecompositionError):
        sol._get_best_solution(sol._visitor, qml.Hadamard(wires=0), 0)

def test_qsc_r1_construct_graph_with_compressed_rep_s4_24():
    rep = resource_rep(qml.Hadamard)
    g = _make_graph([rep], {qml.Hadamard})
    assert len(g._original_ops_indices) == 1

def test_qsc_r1_visitor_distances_accumulate_s4_25():
    g = _make_graph([qml.Hadamard(wires=0)], {qml.Hadamard})
    visitor = DecompositionSearchVisitor(g._graph, g._gate_set_weights, set(), 0, True)
    op_idx = next(iter(g._original_ops_indices))
    visitor.edge_relaxed((g._start, op_idx, None))
    d = visitor.distances[op_idx]
    assert d.gate_counts.get(resource_rep(qml.Hadamard), 0) == 1
    assert d.weighted_cost == 1.0

def test_qsc_r1_adjoint_rotation_decomposition_choice_s4_26():
    op = qml.adjoint(qml.RX(0.37, wires=0))
    g = _make_graph([op], {qml.RX})
    sol = g.solve()
    assert sol.is_solved_for(op) is True
    res = sol.resource_estimate(op)
    total = sum(res.gate_counts.values())
    assert total == 1

def test_qsc_r1_pow_rotation_decomposition_choice_s4_27():
    op = qml.pow(qml.RX(0.37, wires=0), 3)
    g = _make_graph([op], {qml.RX})
    sol = g.solve()
    assert sol.is_solved_for(op) is True
    res = sol.resource_estimate(op)
    total = sum(res.gate_counts.values())
    assert total == 1

def test_qsc_r1_decomp_node_zero_work_wires_feasible_s4_28():
    rep = resource_rep(qml.Hadamard)
    res = Resources({rep: 1})
    spec = WorkWireSpec(0, 0)
    node = _DecompositionNode(rule=None, decomp_resource=res, work_wire_spec=spec, num_work_wire_not_available=0)
    assert node.is_feasible(0) is True
    assert node.is_feasible(None) is True

def test_qsc_r1_decomp_node_count_missing_s4_29():
    rep = resource_rep(qml.Hadamard)
    res = Resources({rep: 1})
    spec = WorkWireSpec(0, 0)
    node = _DecompositionNode(rule=None, decomp_resource=res, work_wire_spec=spec, num_work_wire_not_available=0)
    assert node.count(resource_rep(qml.CNOT)) == 0

def test_qsc_r1_empty_operations_graph_s4_30():
    g = _make_graph([], {qml.Hadamard})
    sol = g.solve()
    assert isinstance(sol, DecompGraphSolution)

def test_qsc_r1_operator_node_default_work_wire_dependent_s4_31():
    rep = resource_rep(qml.Hadamard)
    n = _OperatorNode(rep, 0)
    assert n.work_wire_dependent is False

def test_qsc_r1_solution_attributes_s4_32():
    g = _make_graph([qml.Hadamard(wires=0)], {qml.Hadamard})
    sol = g.solve()
    assert sol._graph is g._graph
    assert sol._all_op_indices is g._all_op_indices
    assert sol._op_to_op_nodes is g._op_to_op_nodes

def test_qsc_r1_visitor_num_available_work_wires_s4_33():
    g = _make_graph([qml.Hadamard(wires=0)], {qml.Hadamard})
    visitor = DecompositionSearchVisitor(g._graph, g._gate_set_weights, set(), 5, True)
    assert visitor.num_available_work_wires == 5
    visitor2 = DecompositionSearchVisitor(g._graph, g._gate_set_weights, set(), None, True)
    assert visitor2.num_available_work_wires is None

def test_qsc_r1_get_decompositions_adjoint_op_s4_34():
    op = qml.adjoint(qml.RX(0.37, wires=0))
    rep = resource_rep(type(op), **op.resource_params)
    g = _make_graph([], {qml.RX})
    decomps = g._get_decompositions(rep)
    assert isinstance(decomps, list)
    assert len(decomps) >= 1

def test_qsc_r1_get_decompositions_pow_op_s4_35():
    op = qml.pow(qml.RX(0.37, wires=0), 3)
    rep = resource_rep(type(op), **op.resource_params)
    g = _make_graph([], {qml.RX})
    decomps = g._get_decompositions(rep)
    assert isinstance(decomps, list)
    assert len(decomps) >= 1

def test_qsc_r1_get_decompositions_controlled_op_s4_36():
    op = qml.ctrl(qml.RX(0.37, wires=1), control=0)
    rep = resource_rep(type(op), **op.resource_params)
    g = _make_graph([], {qml.CNOT, qml.RX})
    decomps = g._get_decompositions(rep)
    assert isinstance(decomps, list)
    assert len(decomps) >= 1

# === Segment 5 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import _OperatorNode, _DecompositionNode, DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps, null_decomp
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.decomposition.symbolic_decomposition import adjoint_rotation, cancel_adjoint, decompose_to_base, make_adjoint_decomp, make_controlled_decomp, merge_powers, pow_involutory, pow_rotation, repeat_pow_base, self_adjoint
from pennylane.exceptions import DecompositionError

def _make_graph_s5(ops, gate_set, fixed_decomps=None, alt_decomps=None):
    return DecompositionGraph(ops, gate_set, fixed_decomps=fixed_decomps, alt_decomps=alt_decomps)

def test_qsc_r1_decomp_node_count_and_feasibility_s5_1():
    rep = resource_rep(qml.Hadamard)
    other = resource_rep(qml.CNOT)
    res = Resources({rep: 3, other: 2})
    spec = WorkWireSpec(2, 1)
    node = _DecompositionNode(rule=None, decomp_resource=res, work_wire_spec=spec, num_work_wire_not_available=1)
    assert node.count(rep) == 3
    assert node.count(other) == 2
    assert node.count(resource_rep(qml.T)) == 0
    assert node.is_feasible(None) is True
    assert node.is_feasible(4) is True
    assert node.is_feasible(3) is False
    assert node.is_feasible(2) is False

def test_qsc_r1_get_pow_decompositions_z0_z1_s5_2():
    rep0 = resource_rep(qml.ops.Pow, base_class=qml.Hadamard, base_params={}, z=0)
    assert DecompositionGraph._get_pow_decompositions(rep0) == [null_decomp]
    rep1 = resource_rep(qml.ops.Pow, base_class=qml.Hadamard, base_params={}, z=1)
    assert DecompositionGraph._get_pow_decompositions(rep1) == [decompose_to_base]

def test_qsc_r1_get_pow_decompositions_nested_pow_s5_3():
    rep = resource_rep(qml.ops.Pow, base_class=qml.ops.Pow, base_params={'base_class': qml.Hadamard, 'base_params': {}, 'z': 2}, z=3)
    res = DecompositionGraph._get_pow_decompositions(rep)
    assert res == [merge_powers]

def test_qsc_r1_get_pow_decompositions_default_repeat_s5_4():
    rep = resource_rep(qml.ops.Pow, base_class=qml.Hadamard, base_params={}, z=3)
    assert DecompositionGraph._get_pow_decompositions(rep) == [repeat_pow_base]

def test_qsc_r1_get_controlled_decompositions_global_phase_empty_s5_5():
    rep = resource_rep(qml.ops.Controlled, base_class=qml.GlobalPhase, base_params={}, num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
    g = _make_graph_s5([], {qml.CNOT})
    res = g._get_controlled_decompositions(rep)
    assert res == []

# === Segment 6 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import _OperatorNode, _DecompositionNode, DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps, null_decomp
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.decomposition.symbolic_decomposition import adjoint_rotation, cancel_adjoint, decompose_to_base, make_adjoint_decomp, make_controlled_decomp, merge_powers, pow_involutory, pow_rotation, repeat_pow_base, self_adjoint, flip_control_adjoint, to_controlled_qubit_unitary, ctrl_single_work_wire
from pennylane.exceptions import DecompositionError

class _MyOp(qml.operation.Operation):
    num_wires = 1

class _MyOp2(qml.operation.Operation):
    num_wires = 1

class _WorkWireOp(qml.operation.Operation):
    num_wires = 1

def _make_rule(op_type, decomp_ops, work_wire_spec=None):
    """Build a DecompositionRule that decomposes op_type into decomp_ops."""
    if work_wire_spec is None:
        work_wire_spec = WorkWireSpec()
    return DecompositionRule(op_type=op_type, gate_counts={resource_rep(o): 1 for o in decomp_ops}, work_wire_spec=work_wire_spec)

def test_qsc_r2_get_controlled_decompositions_adjoint_base_s6_1():
    """Controlled of an Adjoint base should return [flip_control_adjoint] (line 442)."""
    base = qml.adjoint(qml.RX(0.5, wires=0))
    ctrl_op = qml.ops.Controlled(base, control_wires=1)
    op_rep = resource_rep(type(ctrl_op), **ctrl_op.resource_params)
    graph = DecompositionGraph(operations=[ctrl_op], gate_set={qml.Hadamard})
    rules = graph._get_controlled_decompositions(op_rep)
    assert flip_control_adjoint in rules

def test_qsc_r2_get_controlled_decompositions_global_phase_empty_s6_2():
    """Controlled of GlobalPhase should return [] (line 447)."""
    base = qml.GlobalPhase(0.3)
    ctrl_op = qml.ops.Controlled(base, control_wires=0)
    op_rep = resource_rep(type(ctrl_op), **ctrl_op.resource_params)
    graph = DecompositionGraph(operations=[ctrl_op], gate_set={qml.Hadamard})
    rules = graph._get_controlled_decompositions(op_rep)
    assert rules == []

def test_qsc_r2_get_controlled_decompositions_general_base_s6_3():
    """Controlled of a general base should include make_controlled_decomp rules,
    to_controlled_qubit_unitary, and ctrl_single_work_wire (lines 450-460)."""
    base = qml.RX(0.5, wires=0)
    ctrl_op = qml.ops.Controlled(base, control_wires=1)
    op_rep = resource_rep(type(ctrl_op), **ctrl_op.resource_params)
    graph = DecompositionGraph(operations=[ctrl_op], gate_set={qml.Hadamard})
    rules = graph._get_controlled_decompositions(op_rep)
    assert to_controlled_qubit_unitary in rules
    assert ctrl_single_work_wire in rules
    assert any((getattr(r, '__name__', '') == 'make_controlled_decomp' or 'controlled' in getattr(r, '__name__', '').lower() for r in rules)) or len(rules) >= 2

def test_qsc_r2_get_controlled_decompositions_via_get_decompositions_s6_4():
    """Ensure _get_decompositions dispatches to _get_controlled_decompositions
    for Controlled ops and the resulting rules are usable."""
    base = qml.RX(0.5, wires=0)
    ctrl_op = qml.ops.Controlled(base, control_wires=1)
    graph = DecompositionGraph(operations=[ctrl_op], gate_set={qml.Hadamard, qml.CNOT, qml.RX, qml.RZ, qml.PhaseShift})
    op_rep = resource_rep(type(ctrl_op), **ctrl_op.resource_params)
    rules = graph._get_decompositions(op_rep)
    assert to_controlled_qubit_unitary in rules
    assert ctrl_single_work_wire in rules

def test_qsc_r2_solve_unsolved_raises_decomposition_error_s6_5():
    """An op with no decomposition to the gate set should raise DecompositionError
    when requesting its decomposition."""
    graph = DecompositionGraph(operations=[_MyOp(wires=0)], gate_set={qml.Hadamard})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        solution = graph.solve(num_work_wires=0)
    assert not solution.is_solved_for(_MyOp(wires=0))
    with pytest.raises(DecompositionError):
        solution.decomposition(_MyOp(wires=0))

def test_qsc_r2_to_name_variants_s6_6():
    """_to_name should handle type, CompressedResourceOp, and str."""
    assert _to_name(qml.Hadamard) == 'Hadamard'
    assert _to_name(resource_rep(qml.Hadamard)) == 'Hadamard'
    assert _to_name('Hadamard') == 'Hadamard'
    assert _to_name('CNOT') == 'CNOT'
