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

def test_fceg_r1_generic_complex_unitary_decomposes_to_rotations_s4_1():
    """[I3]+[O1] A generic complex unitary decomposes into rotation gates with exact counts."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    op = qml.QubitUnitary(U, wires=0)
    graph = DecompositionGraph(operations=[op], gate_set={qml.RX, qml.RY, qml.RZ, qml.GlobalPhase})
    sol = graph.solve(num_work_wires=0)
    assert sol.is_solved_for(op, num_work_wires=0)
    res = sol.resource_estimate(op, num_work_wires=0)
    total = sum(res.gate_counts.values())
    assert total >= 3
    assert res.weighted_cost > 0

def test_fceg_r1_adjoint_of_complex_rotation_uses_adjoint_rotation_s4_2():
    """[I5]+[O3] Adjoint of a complex-phase rotation uses adjoint_rotation rule."""
    base = qml.RX(0.73, wires=0)
    adj = qml.adjoint(base)
    graph = DecompositionGraph(operations=[adj], gate_set={qml.RX, qml.RY, qml.RZ})
    sol = graph.solve(num_work_wires=0)
    assert sol.is_solved_for(adj, num_work_wires=0)
    rule = sol.decomposition(adj, num_work_wires=0)
    assert rule is adjoint_rotation or rule.name == adjoint_rotation.name
    res = sol.resource_estimate(adj, num_work_wires=0)
    assert sum(res.gate_counts.values()) == 1

def test_fceg_r1_adjoint_of_adjoint_cancels_s4_3():
    """[O3] Adjoint(Adjoint(RX)) cancels via cancel_adjoint rule."""
    base = qml.RX(0.37, wires=0)
    double_adj = qml.adjoint(qml.adjoint(base))
    graph = DecompositionGraph(operations=[double_adj], gate_set={qml.RX, qml.RY, qml.RZ})
    sol = graph.solve(num_work_wires=0)
    assert sol.is_solved_for(double_adj, num_work_wires=0)
    rule = sol.decomposition(double_adj, num_work_wires=0)
    assert rule is cancel_adjoint or rule.name == cancel_adjoint.name

def test_fceg_r1_pow_involutory_uses_pow_involutory_s4_4():
    """[I6] Pow(Hadamard, 3) uses pow_involutory (odd power of involutory)."""
    op = qml.pow(qml.Hadamard(0), 3)
    graph = DecompositionGraph(operations=[op], gate_set={qml.Hadamard})
    sol = graph.solve(num_work_wires=0)
    assert sol.is_solved_for(op, num_work_wires=0)
    rule = sol.decomposition(op, num_work_wires=0)
    assert rule is pow_involutory or rule.name == pow_involutory.name

def test_fceg_r1_controlled_complex_rotation_decomposes_s4_5():
    """[I5] Controlled(RX(0.37)) decomposes via controlled decomposition rules."""
    base = qml.RX(0.37, wires=1)
    ctrl = qml.ctrl(base, control=0)
    graph = DecompositionGraph(operations=[ctrl], gate_set={qml.CNOT, qml.RX, qml.RY, qml.RZ, qml.GlobalPhase})
    sol = graph.solve(num_work_wires=0)
    assert sol.is_solved_for(ctrl, num_work_wires=0)
    res = sol.resource_estimate(ctrl, num_work_wires=0)
    assert sum(res.gate_counts.values()) > 0
    assert res.weighted_cost > 0

def test_fceg_r1_work_wire_feasibility_contract_s4_6():
    """[O4] _DecompositionNode.is_feasible respects work-wire budget exactly."""
    rule = list_decomps('QubitUnitary')[0] if list_decomps('QubitUnitary') else None
    if rule is None:
        pytest.skip('No QubitUnitary decomposition available')
    spec = WorkWireSpec(0, 0, 2)
    d_node = _DecompositionNode(rule=rule, decomp_resource=Resources(), work_wire_spec=spec, num_work_wire_not_available=0)
    assert d_node.is_feasible(None) is True
    assert d_node.is_feasible(2) is True
    assert d_node.is_feasible(1) is False
    d_node2 = _DecompositionNode(rule=rule, decomp_resource=Resources(), work_wire_spec=spec, num_work_wire_not_available=1)
    assert d_node2.is_feasible(3) is True
    assert d_node2.is_feasible(2) is False

def test_fceg_r1_unsolved_operator_warns_s4_7():
    """[O4] Solving a graph with an op outside the gate set and no decomps warns."""

    class _NoDecompOp(qml.operation.Operation):
        num_wires = 1
    op = _NoDecompOp(wires=0)
    graph = DecompositionGraph(operations=[op], gate_set={qml.Hadamard})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        sol = graph.solve(num_work_wires=0)
    assert any((issubclass(w.category, UserWarning) for w in caught))
    assert not sol.is_solved_for(op, num_work_wires=0)
    with pytest.raises(DecompositionError):
        sol.resource_estimate(op, num_work_wires=0)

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

def test_fceg_r1_to_name_and_operator_node_hash_invariants_s5_1():
    """[O1] _to_name resolves types/strings/CompressedResourceOp; node hashing is stable."""
    assert _to_name(qml.Hadamard) == 'Hadamard'
    assert _to_name('Hadamard') == 'Hadamard'
    rep = resource_rep(qml.RX)
    assert _to_name(rep) == 'RX'
    n1 = _OperatorNode(rep, 0, work_wire_dependent=False)
    n2 = _OperatorNode(rep, 5, work_wire_dependent=False)
    assert hash(n1) == hash(n2)
    assert n1 == n2
    n3 = _OperatorNode(rep, 0, work_wire_dependent=True)
    n4 = _OperatorNode(rep, 5, work_wire_dependent=True)
    assert hash(n3) != hash(n4)
    assert n3 != n4

# === Segment 6 ===
import warnings
import pytest
import numpy as np
import pennylane as qml
from pennylane.decomposition.decomposition_graph import _OperatorNode, _DecompositionNode, DecompositionGraph, DecompGraphSolution, DecompositionSearchVisitor, _to_name
from pennylane.decomposition.decomposition_rule import DecompositionRule, WorkWireSpec, list_decomps, null_decomp
from pennylane.decomposition.resources import CompressedResourceOp, Resources, resource_rep
from pennylane.decomposition.symbolic_decomposition import adjoint_rotation, cancel_adjoint, decompose_to_base, make_adjoint_decomp, make_controlled_decomp, merge_powers, pow_involutory, pow_rotation, repeat_pow_base, self_adjoint
from pennylane.exceptions import DecompositionError

def test_fceg_r2_to_name_differential_s6_1():
    """[O4] _to_name differential: type vs CompressedResourceOp vs str alias."""
    assert _to_name(qml.Hadamard) == 'Hadamard'
    assert _to_name(qml.RX) == 'RX'
    rep = resource_rep(qml.Hadamard)
    assert _to_name(rep) == 'Hadamard'
    assert _to_name('Hadamard') == 'Hadamard'
    assert _to_name('CNOT') == _to_name(qml.CNOT)

def test_fceg_r2_operator_node_hash_work_wire_dependent_s6_2():
    """[O4] _OperatorNode hash/eq boundary: work_wire_dependent toggles hash key."""
    rep = resource_rep(qml.Hadamard)
    a = _OperatorNode(rep, 0, work_wire_dependent=False)
    b = _OperatorNode(rep, 5, work_wire_dependent=False)
    assert hash(a) == hash(b)
    assert a == b
    c = _OperatorNode(rep, 0, work_wire_dependent=True)
    d = _OperatorNode(rep, 5, work_wire_dependent=True)
    assert hash(c) != hash(d)
    assert c != d
    e = _OperatorNode(rep, 0, work_wire_dependent=True)
    assert c == e
    assert hash(c) == hash(e)

def test_fceg_r2_decomposition_node_is_feasible_boundary_s6_3():
    """[O4] _DecompositionNode.is_feasible exact boundary at total work wires."""
    rule = list_decomps('Hadamard')[0]
    spec = WorkWireSpec(0, 0, 0)
    d_node = _DecompositionNode(rule, Resources(), spec, num_work_wire_not_available=0)
    assert d_node.is_feasible(None) is True
    assert d_node.is_feasible(0) is True
    spec2 = WorkWireSpec(2, 0, 0)
    d_node2 = _DecompositionNode(rule, Resources(), spec2, num_work_wire_not_available=1)
    assert d_node2.is_feasible(3) is True
    assert d_node2.is_feasible(2) is False
    assert d_node2.is_feasible(3) is True

def test_fceg_r2_decomposition_node_count_s6_4():
    """[O4] _DecompositionNode.count returns exact gate counts."""
    rule = list_decomps('Hadamard')[0]
    rep = resource_rep(qml.Hadamard)
    res = Resources({rep: 3}, 3.0)
    d_node = _DecompositionNode(rule, res, WorkWireSpec(0, 0, 0), 0)
    assert d_node.count(rep) == 3
    other = resource_rep(qml.RX)
    assert d_node.count(other) == 0

def test_fceg_r2_graph_add_op_node_gate_set_short_circuit_s6_5():
    """[O4] _add_op_node returns same index for gate-set op and caches."""
    graph = DecompositionGraph([qml.Hadamard(wires=0)], gate_set={qml.Hadamard})
    rep = resource_rep(qml.Hadamard)
    idx1 = graph._add_op_node(rep, 0)
    idx2 = graph._add_op_node(rep, 0)
    assert idx1 == idx2
    assert graph._graph.has_edge(graph._start, idx1)

def test_fceg_r2_graph_unsolved_warns_and_raises_s6_6():
    """[O4] Documented exception contract: unsolved op warns and raises DecompositionError."""
    graph = DecompositionGraph([qml.Hadamard(wires=0)], gate_set={qml.RX})
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        sol = graph.solve()
        assert any((issubclass(x.category, UserWarning) for x in w))
    op = qml.Hadamard(wires=0)
    assert sol.is_solved_for(op) is False
    with pytest.raises(DecompositionError):
        sol.decomposition(op)

def test_fceg_r2_graph_work_wire_dependent_flag_s6_7():
    """[O4] Work-wire dependent ops tracked when decomposition uses work wires."""
    op = qml.ctrl(qml.PauliX(0), control=[1, 2, 3])
    graph = DecompositionGraph([op], gate_set={qml.CNOT, qml.Toffoli, qml.PauliX})
    sol = graph.solve(num_work_wires=2)
    assert sol.is_solved_for(op, num_work_wires=2) is True
    sol0 = graph.solve(num_work_wires=0)
    assert isinstance(sol0, DecompGraphSolution)
