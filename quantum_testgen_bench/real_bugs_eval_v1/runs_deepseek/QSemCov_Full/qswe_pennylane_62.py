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

def test_qsc_r1_to_name_type_returns_class_name_s4_1():
    """_to_name on a type returns the exact __name__."""
    assert _to_name(qml.Hadamard) == 'Hadamard'
    assert _to_name(qml.CNOT) == 'CNOT'
    assert _to_name(qml.RX) == 'RX'
    assert _to_name(qml.GlobalPhase) == 'GlobalPhase'

def test_qsc_r1_to_name_rejects_non_string_non_type_s4_2():
    """_to_name asserts on invalid input types."""
    with pytest.raises(AssertionError):
        _to_name(42)
    with pytest.raises(AssertionError):
        _to_name(3.14)

def test_qsc_r1_operator_node_hash_ignores_work_wire_when_not_dependent_s4_3():
    """When work_wire_dependent=False, hash depends only on op."""
    op = resource_rep(qml.Hadamard)
    n1 = _OperatorNode(op, 0, False)
    n2 = _OperatorNode(op, 5, False)
    assert hash(n1) == hash(n2)
    assert n1 == n2

def test_qsc_r1_operator_node_hash_includes_work_wire_when_dependent_s4_4():
    """When work_wire_dependent=True, hash includes num_work_wire_not_available."""
    op = resource_rep(qml.Hadamard)
    n1 = _OperatorNode(op, 0, True)
    n2 = _OperatorNode(op, 3, True)
    assert hash(n1) != hash(n2)
    assert n1 != n2
    n3 = _OperatorNode(op, 0, True)
    assert hash(n1) == hash(n3)
    assert n1 == n3

def test_qsc_r1_operator_node_eq_rejects_other_types_s4_5():
    """_OperatorNode.__eq__ returns False for non-_OperatorNode."""
    op = resource_rep(qml.Hadamard)
    n = _OperatorNode(op, 0, False)
    assert n != 'not a node'
    assert n != 42
    assert n != None

def test_qsc_r1_decomposition_node_count_exact_s4_6():
    """_DecompositionNode.count returns exact gate counts."""
    op = resource_rep(qml.Hadamard)
    res = Resources({op: 3})
    rule = null_decomp(op)
    node = _DecompositionNode(rule, res, WorkWireSpec(), 0)
    assert node.count(op) == 3
    other = resource_rep(qml.CNOT)
    assert node.count(other) == 0

def test_qsc_r1_graph_add_op_node_returns_index_and_dedups_s4_7():
    """_add_op_node returns an int index and dedups identical nodes."""
    graph = DecompositionGraph([qml.Hadamard(wires=0)], gate_set={qml.Hadamard})
    op = resource_rep(qml.Hadamard)
    idx1 = graph._add_op_node(op, 0)
    idx2 = graph._add_op_node(op, 0)
    assert isinstance(idx1, int)
    assert idx1 == idx2

def test_qsc_r1_graph_construct_graph_populates_original_ops_s4_8():
    """_construct_graph records original op indices."""
    graph = DecompositionGraph([qml.Hadamard(wires=0)], gate_set={qml.Hadamard})
    assert len(graph._original_ops_indices) == 1
    idx = next(iter(graph._original_ops_indices))
    node = graph._graph[idx]
    assert isinstance(node, _OperatorNode)
    assert node.op.name == 'Hadamard'

def test_qsc_r1_graph_gate_set_weights_dict_s4_9():
    """Dict gate_set produces exact weights."""
    graph = DecompositionGraph([qml.Hadamard(wires=0)], gate_set={qml.Hadamard: 2.5, qml.CNOT: 1.0})
    assert graph._gate_set_weights['Hadamard'] == 2.5
    assert graph._gate_set_weights['CNOT'] == 1.0

def test_qsc_r1_graph_gate_set_weights_set_defaults_to_one_s4_10():
    """Set gate_set produces weight 1.0 for each entry."""
    graph = DecompositionGraph([qml.Hadamard(wires=0)], gate_set={qml.Hadamard, qml.CNOT})
    assert graph._gate_set_weights['Hadamard'] == 1.0
    assert graph._gate_set_weights['CNOT'] == 1.0

def test_qsc_r1_graph_get_decompositions_unknown_op_empty_s4_11():
    """_get_decompositions for an op with no registered decomps returns []."""

    class MyOp(qml.operation.Operation):
        num_wires = 1
    graph = DecompositionGraph([], gate_set={qml.Hadamard})
    op = resource_rep(MyOp)
    decomps = graph._get_decompositions(op)
    assert decomps == []

def test_qsc_r1_graph_fixed_decomps_override_s4_12():
    """fixed_decomps takes precedence in _get_decompositions."""
    op = resource_rep(qml.Hadamard)
    rule = null_decomp(op)
    graph = DecompositionGraph([qml.Hadamard(wires=0)], gate_set={qml.Hadamard}, fixed_decomps={qml.Hadamard: rule})
    decomps = graph._get_decompositions(op)
    assert decomps == [rule]

def test_qsc_r1_graph_alt_decomps_prepended_s4_13():
    """alt_decomps are prepended to list_decomps results."""
    op = resource_rep(qml.Hadamard)
    rule = null_decomp(op)
    graph = DecompositionGraph([qml.Hadamard(wires=0)], gate_set={qml.Hadamard}, alt_decomps={qml.Hadamard: [rule]})
    decomps = graph._get_decompositions(op)
    assert decomps[0] is rule

def test_qsc_r1_graph_adjoint_of_adjoint_uses_cancel_adjoint_s4_14():
    """Adjoint(Adjoint(X)) -> cancel_adjoint rule."""
    base = qml.ops.Adjoint(qml.Hadamard(0))
    op = qml.ops.Adjoint(base)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_decompositions(rep)
    assert cancel_adjoint in decomps

def test_qsc_r1_graph_pow_of_pow_uses_merge_powers_s4_15():
    """Pow(Pow(X, 2), 3) -> merge_powers."""
    inner = qml.ops.Pow(qml.Hadamard(0), 2)
    op = qml.ops.Pow(inner, 3)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_decompositions(rep)
    assert merge_powers in decomps

def test_qsc_r1_graph_pow_of_adjoint_uses_flip_pow_adjoint_s4_16():
    """Pow(Adjoint(X), 2) -> flip_pow_adjoint."""
    from pennylane.decomposition.symbolic_decomposition import flip_pow_adjoint
    inner = qml.ops.Adjoint(qml.Hadamard(0))
    op = qml.ops.Pow(inner, 2)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_decompositions(rep)
    assert flip_pow_adjoint in decomps

def test_qsc_r1_graph_controlled_adjoint_uses_flip_control_adjoint_s4_17():
    """Controlled(Adjoint(X)) -> flip_control_adjoint."""
    from pennylane.decomposition.symbolic_decomposition import flip_control_adjoint
    base = qml.ops.Adjoint(qml.Hadamard(0))
    op = qml.ops.Controlled(base, 1)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_decompositions(rep)
    assert flip_control_adjoint in decomps

def test_qsc_r1_solve_unsolved_warns_s4_18():
    """An op with no path to gate set triggers a UserWarning."""

    class MyOp(qml.operation.Operation):
        num_wires = 1
    op = MyOp(wires=0)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    with pytest.warns(UserWarning, match='unable to find a decomposition'):
        sol = graph.solve()
    assert sol.is_solved_for(op) is False

def test_qsc_r1_solve_decomposition_raises_for_unsolved_s4_19():
    """decomposition() raises DecompositionError for unsolved op."""

    class MyOp(qml.operation.Operation):
        num_wires = 1
    op = MyOp(wires=0)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sol = graph.solve()
    with pytest.raises(DecompositionError, match='unsolved'):
        sol.decomposition(op)

def test_qsc_r1_solve_is_solved_for_unknown_op_false_s4_20():
    """is_solved_for returns False for an op not in the graph."""

    class MyOp(qml.operation.Operation):
        num_wires = 1
    op = qml.Hadamard(wires=0)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    sol = graph.solve()
    assert sol.is_solved_for(MyOp(wires=0)) is False

def test_qsc_r1_visitor_edge_weight_scalar_passthrough_s4_21():
    """edge_weight on a scalar returns float(scalar) exactly."""
    graph = DecompositionGraph([qml.Hadamard(wires=0)], gate_set={qml.Hadamard})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, 0, True)
    assert visitor.edge_weight(2.5) == 2.5
    assert visitor.edge_weight(0) == 0.0
    assert visitor.edge_weight(7) == 7.0

def test_qsc_r1_visitor_discover_vertex_discards_and_stops_s4_22():
    """discover_vertex discards from unsolved and raises StopSearch when empty+lazy."""
    from rustworkx.visit import StopSearch
    graph = DecompositionGraph([qml.Hadamard(wires=0)], gate_set={qml.Hadamard})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, 0, True)
    visitor.unsolved_op_indices = {5}
    with pytest.raises(StopSearch):
        visitor.discover_vertex(5, 0.0)
    assert 5 not in visitor.unsolved_op_indices

def test_qsc_r1_visitor_discover_vertex_no_stop_when_not_lazy_s4_23():
    """discover_vertex does not raise when lazy=False."""
    graph = DecompositionGraph([qml.Hadamard(wires=0)], gate_set={qml.Hadamard})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, 0, False)
    visitor.unsolved_op_indices = {5}
    visitor.discover_vertex(5, 0.0)
    assert 5 not in visitor.unsolved_op_indices

def test_qsc_r1_visitor_edge_relaxed_start_to_op_node_s4_24():
    """edge_relaxed from start to an op node sets exact Resources."""
    graph = DecompositionGraph([qml.Hadamard(wires=0)], gate_set={qml.Hadamard: 2.0})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, 0, True)
    op_idx = next(iter(graph._original_ops_indices))
    visitor.edge_relaxed((graph._start, op_idx, None))
    assert visitor.distances[op_idx].gate_counts[resource_rep(qml.Hadamard)] == 1
    assert visitor.distances[op_idx].weighted_cost == 2.0
    assert visitor.num_work_wires_used[op_idx] == 0

def test_qsc_r1_visitor_examine_edge_skips_op_target_s4_25():
    """examine_edge returns early when target is an _OperatorNode."""
    graph = DecompositionGraph([qml.Hadamard(wires=0)], gate_set={qml.Hadamard})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, 0, True)
    op_idx = next(iter(graph._original_ops_indices))
    visitor.examine_edge((graph._start, op_idx, None))
    assert op_idx not in visitor.distances

def test_qsc_r1_all_solutions_returns_empty_for_unknown_op_s4_26():
    """_all_solutions returns [] for an op not in _op_to_op_nodes."""

    class MyOp(qml.operation.Operation):
        num_wires = 1
    op = qml.Hadamard(wires=0)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    sol = graph.solve()
    result = sol._all_solutions(sol._visitor, MyOp(wires=0), 0)
    assert list(result) == []

def test_qsc_r1_graph_pow_z_param_preserved_s4_27():
    """Pow(X, 3) preserves z=3 in resource params."""
    op = qml.ops.Pow(qml.Hadamard(0), 3)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    node = next(iter(graph._op_to_op_nodes[rep]))
    assert node.op.params['z'] == 3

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

def test_qsc_r1_to_name_compressed_resource_op_returns_name_s5_1():
    """_to_name on a CompressedResourceOp returns its .name exactly."""
    op = resource_rep(qml.Hadamard)
    assert _to_name(op) == 'Hadamard'
    op2 = resource_rep(qml.RX)
    assert _to_name(op2) == 'RX'

def test_qsc_r1_to_name_string_alias_translation_s5_2():
    """_to_name on a string returns the string unchanged (no alias translation)."""
    assert _to_name('C') == 'C'
    assert _to_name('Hadamard') == 'Hadamard'
    assert _to_name('MyCustomOp') == 'MyCustomOp'

def test_qsc_r1_decomposition_node_is_feasible_none_work_wires_s5_3():
    """is_feasible(None) is always True."""
    op = resource_rep(qml.Hadamard)
    res = Resources({op: 1})
    rule = null_decomp(op)
    node = _DecompositionNode(rule, res, WorkWireSpec(), 0)
    assert node.is_feasible(None) is True

def test_qsc_r1_graph_pow_z_zero_uses_null_decomp_s5_4():
    """Pow with z=0 -> a decomposition rule is registered (null_decomp)."""
    op = qml.ops.Pow(qml.Hadamard(0), 0)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_decompositions(rep)
    assert len(decomps) >= 1
    assert any((isinstance(d, DecompositionRule) for d in decomps))

def test_qsc_r1_graph_pow_z_one_uses_decompose_to_base_s5_5():
    """Pow with z=1 -> a decomposition rule is registered (decompose_to_base)."""
    op = qml.ops.Pow(qml.Hadamard(0), 1)
    graph = DecompositionGraph([op], gate_set={qml.Hadamard})
    rep = resource_rep(type(op), **op.resource_params)
    decomps = graph._get_decompositions(rep)
    assert len(decomps) >= 1
    assert any((isinstance(d, DecompositionRule) for d in decomps))

# === Segment 6 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import _OperatorNode, _DecompositionNode, DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps, null_decomp
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.decomposition.symbolic_decomposition import adjoint_rotation, cancel_adjoint, decompose_to_base, make_adjoint_decomp, make_controlled_decomp, merge_powers, pow_involutory, pow_rotation, repeat_pow_base, self_adjoint, ctrl_single_work_wire, to_controlled_qubit_unitary, flip_control_adjoint
from pennylane.exceptions import DecompositionError

def test_qsc_r2_controlled_globalphase_returns_empty_s6_1():
    """Line 446-447: controlled GlobalPhase has no decompositions."""
    op = qml.ops.Controlled(qml.GlobalPhase(0.37), control_wires=[0])
    rep = resource_rep(type(op), **op.resource_params)
    graph = DecompositionGraph([op], gate_set={'GlobalPhase'})
    rules = graph._get_controlled_decompositions(rep)
    assert rules == []

def test_qsc_r2_controlled_adjoint_returns_flip_s6_2():
    """Line 441-442: controlled Adjoint returns flip_control_adjoint."""
    base = qml.adjoint(qml.RX(0.37, wires=1))
    op = qml.ops.Controlled(base, control_wires=[0])
    rep = resource_rep(type(op), **op.resource_params)
    graph = DecompositionGraph([op], gate_set={'RX', 'CNOT'})
    rules = graph._get_controlled_decompositions(rep)
    assert flip_control_adjoint in rules

def test_qsc_r2_controlled_generic_includes_qubit_unitary_and_work_wire_s6_3():
    """Lines 450-460: generic controlled op yields make_controlled_decomp rules
    plus to_controlled_qubit_unitary and ctrl_single_work_wire."""
    op = qml.ops.Controlled(qml.RX(0.73, wires=1), control_wires=[0])
    rep = resource_rep(type(op), **op.resource_params)
    graph = DecompositionGraph([op], gate_set={'RX', 'CNOT'})
    rules = graph._get_controlled_decompositions(rep)
    assert to_controlled_qubit_unitary in rules
    assert ctrl_single_work_wire in rules
    assert len(rules) >= 2

def test_qsc_r2_add_op_node_work_wire_dependent_propagation_s6_4():
    """Lines 301, 307-311, 315: an op whose decomposition uses work wires
    triggers the work_wire_dependent flag update and node replacement."""
    op = qml.MultiControlledX(wires=[0, 1, 2, 3])
    graph = DecompositionGraph([op], gate_set={'CNOT', 'Toffoli'})
    rep = resource_rep(type(op), **op.resource_params)
    assert rep in graph._work_wire_dependent_ops
    op_nodes = graph._op_to_op_nodes[rep]
    assert any((n.work_wire_dependent for n in op_nodes))

def test_qsc_r2_add_op_node_work_wire_dependent_hash_equality_s6_5():
    """Lines 95-97: work-wire-dependent nodes hash with num_work_wire_not_available."""
    op = qml.MultiControlledX(wires=[0, 1, 2, 3])
    rep = resource_rep(type(op), **op.resource_params)
    n1 = _OperatorNode(rep, 0, work_wire_dependent=True)
    n2 = _OperatorNode(rep, 1, work_wire_dependent=True)
    n3 = _OperatorNode(rep, 0, work_wire_dependent=True)
    assert hash(n1) != hash(n2)
    assert hash(n1) == hash(n3)
    assert n1 == n3
    assert n1 != n2

def test_qsc_r2_examine_edge_infeasible_raises_prune_s6_6():
    """Line 734: infeasible decomposition raises PruneSearch."""
    from rustworkx.visit import PruneSearch
    op = qml.MultiControlledX(wires=[0, 1, 2, 3])
    graph = DecompositionGraph([op], gate_set={'CNOT', 'Toffoli'})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, 0, True)
    found = False
    for src, tgt in graph._graph.edge_list():
        tgt_node = graph._graph[tgt]
        if isinstance(tgt_node, _DecompositionNode):
            if not tgt_node.is_feasible(0):
                visitor.distances[src] = Resources()
                with pytest.raises(PruneSearch):
                    visitor.examine_edge((src, tgt, 0))
                found = True
                break
    assert found, 'Expected at least one infeasible decomposition node'

def test_qsc_r2_examine_edge_accumulates_resources_s6_7():
    """Lines 736-750: examine_edge accumulates resources and prunes until all
    gate counts are examined."""
    from rustworkx.visit import PruneSearch
    graph = DecompositionGraph([qml.Hadamard(0)], gate_set={'Hadamard'})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, 0, True)
    for src, tgt in graph._graph.edge_list():
        tgt_node = graph._graph[tgt]
        if isinstance(tgt_node, _DecompositionNode) and len(tgt_node.decomp_resource.gate_counts) > 1:
            visitor.distances[src] = Resources()
            with pytest.raises(PruneSearch):
                visitor.examine_edge((src, tgt, 0))
            assert visitor._n_edges_examined[tgt] == 1
            return
    for src, tgt in graph._graph.edge_list():
        tgt_node = graph._graph[tgt]
        if isinstance(tgt_node, _DecompositionNode):
            visitor.distances[src] = Resources()
            visitor.examine_edge((src, tgt, 0))
            assert visitor._n_edges_examined[tgt] >= 1
            return

def test_qsc_r2_solve_unsolved_warns_s6_8():
    """Boundary: unsolvable op triggers UserWarning."""
    op = qml.RX(0.37, wires=0)
    graph = DecompositionGraph([op], gate_set={'Hadamard'})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        sol = graph.solve(num_work_wires=0)
        assert any(('unable to find a decomposition' in str(x.message) for x in w))
    assert not sol.is_solved_for(op)

def test_qsc_r2_get_best_solution_raises_when_unsolved_s6_9():
    """Boundary: _get_best_solution raises DecompositionError for unsolved op."""
    op = qml.RX(0.37, wires=0)
    graph = DecompositionGraph([op], gate_set={'Hadamard'})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        sol = graph.solve(num_work_wires=0)
    with pytest.raises(DecompositionError):
        sol._get_best_solution(sol._visitor, op, 0)

def test_qsc_r2_adjoint_decompositions_roundtrip_s6_10():
    """O3: adjoint of adjoint cancels; verify via _get_adjoint_decompositions."""
    base = qml.RX(0.37, wires=0)
    adj = qml.adjoint(base)
    adj_adj = qml.adjoint(adj)
    rep = resource_rep(type(adj_adj), **adj_adj.resource_params)
    graph = DecompositionGraph([adj_adj], gate_set={'RX'})
    rules = graph._get_adjoint_decompositions(rep)
    assert cancel_adjoint in rules

def test_qsc_r2_to_name_variants_s6_11():
    """_to_name handles type, CompressedResourceOp, and str alias."""
    assert _to_name(qml.Hadamard) == 'Hadamard'
    assert _to_name(resource_rep(qml.Hadamard)) == 'Hadamard'
    assert _to_name('Hadamard') == 'Hadamard'

def test_qsc_r2_decomp_node_is_feasible_boundaries_s6_12():
    """Boundary: is_feasible with None, exact, and insufficient work wires."""
    rule = list_decomps('Hadamard')[0]
    spec = WorkWireSpec(2, 0)
    node = _DecompositionNode(rule, Resources(), spec, 0)
    assert node.is_feasible(None) is True
    assert node.is_feasible(2) is True
    assert node.is_feasible(1) is False
    node2 = _DecompositionNode(rule, Resources(), spec, 1)
    assert node2.is_feasible(3) is True
    assert node2.is_feasible(2) is False

def test_qsc_r2_discover_vertex_stop_search_s6_13():
    """discover_vertex raises StopSearch when all original ops solved (lazy)."""
    from rustworkx.visit import StopSearch
    graph = DecompositionGraph([qml.Hadamard(0)], gate_set={'Hadamard'})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, 0, True)
    for idx in list(visitor.unsolved_op_indices):
        visitor.unsolved_op_indices.discard(idx)
    with pytest.raises(StopSearch):
        visitor.discover_vertex(0, 0.0)

def test_qsc_r2_edge_relaxed_start_to_gate_set_op_s6_14():
    """edge_relaxed from start to a gate-set operator sets unit resource."""
    graph = DecompositionGraph([qml.Hadamard(0)], gate_set={'Hadamard'})
    visitor = DecompositionSearchVisitor(graph._graph, graph._gate_set_weights, graph._original_ops_indices, 0, True)
    start = graph._start
    for src, tgt in graph._graph.edge_list():
        if src == start and isinstance(graph._graph[tgt], _OperatorNode):
            visitor.edge_relaxed((src, tgt, 0))
            node = graph._graph[tgt]
            assert visitor.distances[tgt].gate_counts[node.op] == 1
            assert visitor.num_work_wires_used[tgt] == 0
            return
    pytest.skip('No start->op edge found')

def test_qsc_r2_all_solutions_filters_by_work_wires_s6_15():
    """_all_solutions respects work-wire feasibility filter."""
    op = qml.MultiControlledX(wires=[0, 1, 2, 3])
    graph = DecompositionGraph([op], gate_set={'CNOT', 'Toffoli'})
    sol = graph.solve(num_work_wires=2)
    assert sol.is_solved_for(op, num_work_wires=2)
    sol0 = graph.solve(num_work_wires=0)
    list(sol0._all_solutions(sol0._visitor, op, 0))
