# === Segment 0 ===
import networkx as nx
import pytest
import cirq

def _make_device_graph():
    """Device graph whose nodes are Qid objects (required by the router)."""
    q = cirq.LineQubit.range(5)
    return nx.Graph([(q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[4])])

def _make_circuit():
    q = cirq.LineQubit.range(5)
    return cirq.Circuit([cirq.CNOT(q[0], q[4]), cirq.CNOT(q[1], q[3]), cirq.X(q[2]), cirq.CNOT(q[0], q[2])])

def _make_swap_forcing_circuit():
    """A star-shaped circuit that cannot be embedded in a line without swaps."""
    q = cirq.LineQubit.range(5)
    return cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[0], q[2]), cirq.CNOT(q[0], q[3]), cirq.CNOT(q[0], q[4])])

def _assert_routed_on_device(routed, device_graph):
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            qs = sorted(op.qubits)
            assert device_graph.has_edge(qs[0], qs[1])

def test_route_cqc_call_defaults_s0_1():
    """Exercises __call__ with default arguments (lines 117-157)."""
    device_graph = _make_device_graph()
    router = cirq.RouteCQC(device_graph)
    circuit = _make_circuit()
    routed = router(circuit)
    assert isinstance(routed, cirq.AbstractCircuit)
    _assert_routed_on_device(routed, device_graph)
    for op in routed.all_operations():
        assert not any((isinstance(t, cirq.RoutingSwapTag) for t in op.tags))

def test_route_cqc_call_tag_inserted_swaps_s0_2():
    """Exercises __call__ with tag_inserted_swaps=True."""
    device_graph = _make_device_graph()
    router = cirq.RouteCQC(device_graph)
    circuit = _make_swap_forcing_circuit()
    routed = router(circuit, tag_inserted_swaps=True)
    assert isinstance(routed, cirq.AbstractCircuit)
    _assert_routed_on_device(routed, device_graph)
    tagged_swaps = [op for op in routed.all_operations() if any((isinstance(t, cirq.RoutingSwapTag) for t in op.tags))]
    assert len(tagged_swaps) > 0
    for op in tagged_swaps:
        assert cirq.num_qubits(op) == 2
        qs = sorted(op.qubits)
        assert device_graph.has_edge(qs[0], qs[1])

def test_route_cqc_call_lookahead_radius_s0_3():
    """Exercises __call__ with a custom lookahead_radius."""
    device_graph = _make_device_graph()
    router = cirq.RouteCQC(device_graph)
    circuit = _make_swap_forcing_circuit()
    routed = router(circuit, lookahead_radius=1)
    assert isinstance(routed, cirq.AbstractCircuit)
    _assert_routed_on_device(routed, device_graph)

def test_route_cqc_call_initial_mapper_s0_4():
    """Exercises __call__ with an explicit initial_mapper."""
    device_graph = _make_device_graph()
    router = cirq.RouteCQC(device_graph)
    circuit = _make_circuit()
    initial_mapper = cirq.LineInitialMapper(device_graph)
    routed = router(circuit, initial_mapper=initial_mapper)
    assert isinstance(routed, cirq.AbstractCircuit)
    _assert_routed_on_device(routed, device_graph)

def test_route_cqc_call_context_s0_5():
    """Exercises __call__ with a TransformerContext."""
    device_graph = _make_device_graph()
    router = cirq.RouteCQC(device_graph)
    circuit = _make_circuit()
    context = cirq.TransformerContext(deep=False)
    routed = router(circuit, context=context)
    assert isinstance(routed, cirq.AbstractCircuit)
    _assert_routed_on_device(routed, device_graph)

def test_route_cqc_call_all_args_s0_6():
    """Exercises __call__ with all arguments supplied at once."""
    device_graph = _make_device_graph()
    router = cirq.RouteCQC(device_graph)
    circuit = _make_swap_forcing_circuit()
    initial_mapper = cirq.LineInitialMapper(device_graph)
    context = cirq.TransformerContext(deep=False)
    routed = router(circuit, lookahead_radius=2, tag_inserted_swaps=True, initial_mapper=initial_mapper, context=context)
    assert isinstance(routed, cirq.AbstractCircuit)
    _assert_routed_on_device(routed, device_graph)

def test_route_cqc_call_raises_on_three_qubit_op_s0_7():
    """Exercises the ValueError branch reached via __call__ -> route_circuit."""
    device_graph = _make_device_graph()
    router = cirq.RouteCQC(device_graph)
    q = cirq.LineQubit.range(5)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router(circuit)

def test_route_cqc_call_matches_route_circuit_s0_8():
    """Verifies __call__ returns the same circuit as route_circuit."""
    device_graph = _make_device_graph()
    router = cirq.RouteCQC(device_graph)
    circuit = _make_circuit()
    routed_call = router(circuit)
    routed_direct, _, _ = router.route_circuit(circuit)
    assert routed_call == routed_direct

# === Segment 1 ===
import networkx as nx
import pytest
import cirq

def test_route_cqc_eq_same_graph_s1_1():
    """Line 567: __eq__ returns True for equal device graphs."""
    graph = nx.Graph([(0, 1), (1, 2), (2, 3)])
    router_a = cirq.RouteCQC(graph)
    router_b = cirq.RouteCQC(graph)
    assert router_a == router_b
    assert router_a.__eq__(router_b) is True

def test_route_cqc_eq_equal_but_distinct_graphs_s1_2():
    """Line 567: __eq__ returns True for structurally equal but distinct graphs."""
    graph_a = nx.Graph([(0, 1), (1, 2), (2, 3)])
    graph_b = nx.Graph([(0, 1), (1, 2), (2, 3)])
    assert graph_a is not graph_b
    router_a = cirq.RouteCQC(graph_a)
    router_b = cirq.RouteCQC(graph_b)
    assert router_a == router_b

def test_route_cqc_eq_different_graphs_s1_3():
    """Line 567: __eq__ returns False for non-equal device graphs."""
    graph_a = nx.Graph([(0, 1), (1, 2), (2, 3)])
    graph_b = nx.Graph([(0, 1), (1, 2), (2, 4)])
    router_a = cirq.RouteCQC(graph_a)
    router_b = cirq.RouteCQC(graph_b)
    assert router_a != router_b
    assert router_a.__eq__(router_b) is False

def test_route_cqc_eq_different_node_counts_s1_4():
    """Line 567: __eq__ returns False when graphs have different sizes."""
    graph_a = nx.Graph([(0, 1), (1, 2)])
    graph_b = nx.Graph([(0, 1), (1, 2), (2, 3)])
    router_a = cirq.RouteCQC(graph_a)
    router_b = cirq.RouteCQC(graph_b)
    assert router_a != router_b

def test_route_cqc_eq_directed_vs_undirected_s1_5():
    """Line 567: __eq__ distinguishes directed from undirected graphs."""
    graph_undirected = nx.Graph([(0, 1), (1, 2)])
    graph_directed = nx.DiGraph([(0, 1), (1, 2)])
    router_a = cirq.RouteCQC(graph_undirected)
    router_b = cirq.RouteCQC(graph_directed)
    assert router_a != router_b

def test_route_cqc_eq_self_s1_6():
    """Line 567: __eq__ returns True when compared with itself."""
    graph = nx.Graph([(0, 1), (1, 2), (2, 3)])
    router = cirq.RouteCQC(graph)
    assert router == router
    assert router.__eq__(router) is True

# === Segment 2 ===
import networkx as nx
import cirq

def test_route_cqc_repr_s2_1():
    device_graph = nx.Graph([(0, 1), (1, 2), (2, 3)])
    router = cirq.RouteCQC(device_graph)
    result = repr(router)
    expected = f'cirq.RouteCQC(nx.Graph({dict(device_graph.adjacency())}))'
    assert result == expected
    assert result.startswith('cirq.RouteCQC(nx.Graph(')
    assert result.endswith('))')

def test_route_cqc_repr_directed_graph_s2_2():
    device_graph = nx.DiGraph([(0, 1), (1, 2)])
    router = cirq.RouteCQC(device_graph)
    result = repr(router)
    expected = f'cirq.RouteCQC(nx.Graph({dict(device_graph.adjacency())}))'
    assert result == expected
    assert 'cirq.RouteCQC(nx.Graph(' in result

def test_route_cqc_repr_empty_graph_s2_3():
    device_graph = nx.Graph()
    router = cirq.RouteCQC(device_graph)
    result = repr(router)
    assert result == 'cirq.RouteCQC(nx.Graph({}))'

# === Segment 3 ===
import pytest
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC

def test_multi_qubit_measurement_last_moment_s3_1():
    """Covers lines 285-288: multi-qubit measurement in the last moment is appended as-is."""
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(*q, key='m'))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(single_qubit_ops) == 1
    assert len(single_qubit_ops[0]) == 1
    op = single_qubit_ops[0][0]
    assert op == cirq.measure(*q, key='m')
    assert len(op.qubits) == 3
    assert all((len(m) == 0 for m in two_qubit_ops))

def test_multi_qubit_measurement_default_key_intermediate_s3_2():
    """Covers lines 285-286, 289-290: intermediate multi-qubit measurement with default key
    is split into single-qubit measurements."""
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(*q), cirq.X(q[0]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    first_timestep_ops = single_qubit_ops[0]
    measurements = [op for op in first_timestep_ops if cirq.is_measurement(op)]
    assert len(measurements) == 3
    for op in measurements:
        assert len(op.qubits) == 1
    measured_qubits = {op.qubits[0] for op in measurements}
    assert measured_qubits == set(q)
    assert cirq.X(q[0]) in first_timestep_ops

def test_multi_qubit_measurement_explicit_default_key_intermediate_s3_3():
    """Covers line 289 branch where key equals the default key explicitly."""
    q = cirq.LineQubit.range(3)
    default_key = cirq.measure(*q).gate.key
    circuit = cirq.Circuit(cirq.measure(*q, key=default_key), cirq.X(q[0]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    first_timestep_ops = single_qubit_ops[0]
    measurements = [op for op in first_timestep_ops if cirq.is_measurement(op)]
    assert len(measurements) == 3
    for op in measurements:
        assert len(op.qubits) == 1
    measured_qubits = {op.qubits[0] for op in measurements}
    assert measured_qubits == set(q)

def test_multi_qubit_measurement_custom_key_intermediate_raises_s3_4():
    """Covers line 292: intermediate multi-qubit measurement with a custom key raises ValueError."""
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(*q, key='custom_key'), cirq.X(q[0]))
    with pytest.raises(ValueError, match='custom key are not supported'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_multi_qubit_measurement_custom_key_last_moment_ok_s3_5():
    """Covers lines 285-288 with a custom key in the last moment (no error)."""
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(*q, key='custom_key'))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(single_qubit_ops) == 1
    assert len(single_qubit_ops[0]) == 1
    assert single_qubit_ops[0][0] == cirq.measure(*q, key='custom_key')

# === Segment 4 ===
import networkx as nx
import pytest
import cirq

def _make_directed_graph():
    """Directed graph: 0 -> 1 -> 2 (unidirectional edges)."""
    g = nx.DiGraph()
    g.add_edge(cirq.LineQubit(0), cirq.LineQubit(1))
    g.add_edge(cirq.LineQubit(1), cirq.LineQubit(2))
    return g

def test_replace_swaps_non_routing_swap_untouched_s4_1():
    """Line 328-329: op not in routing_swaps is returned unchanged."""
    q0, q1 = cirq.LineQubit.range(2)
    graph = _make_directed_graph()
    router = cirq.RouteCQC(graph)
    swap = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap)
    result = router._replace_swaps_with_directional_decomposition(circuit, set())
    ops = list(result.all_operations())
    assert len(ops) == 1
    assert ops[0] == swap
    assert isinstance(ops[0].gate, cirq.SwapPowGate)

def test_replace_swaps_unidirectional_forward_decomposed_s4_2():
    """Lines 331-349: unidirectional forward edge -> Hadamard decomposition."""
    q0, q1 = cirq.LineQubit.range(2)
    graph = _make_directed_graph()
    router = cirq.RouteCQC(graph)
    swap = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap)
    routing_swaps = {swap}
    result = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    ops = list(result.all_operations())
    assert len(ops) == 7
    assert ops[0] == cirq.CNOT(q0, q1)
    assert ops[1] == cirq.H(q0)
    assert ops[2] == cirq.H(q1)
    assert ops[3] == cirq.CNOT(q0, q1)
    assert ops[4] == cirq.H(q0)
    assert ops[5] == cirq.H(q1)
    assert ops[6] == cirq.CNOT(q0, q1)
    cirq.testing.assert_allclose_up_to_global_phase(cirq.Circuit(ops).unitary(), cirq.unitary(cirq.SWAP), atol=1e-06)

def test_replace_swaps_unidirectional_reverse_decomposed_s4_3():
    """Lines 331-349: unidirectional reverse edge -> ctrl/tgt swapped."""
    q0, q1 = cirq.LineQubit.range(2)
    graph = _make_directed_graph()
    router = cirq.RouteCQC(graph)
    swap = cirq.SWAP(q1, q0)
    circuit = cirq.Circuit(swap)
    routing_swaps = {swap}
    result = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    ops = list(result.all_operations())
    assert len(ops) == 7
    assert ops[0] == cirq.CNOT(q0, q1)
    assert ops[1] == cirq.H(q0)
    assert ops[2] == cirq.H(q1)
    assert ops[3] == cirq.CNOT(q0, q1)
    assert ops[4] == cirq.H(q0)
    assert ops[5] == cirq.H(q1)
    assert ops[6] == cirq.CNOT(q0, q1)
    cirq.testing.assert_allclose_up_to_global_phase(cirq.Circuit(ops).unitary(), cirq.unitary(cirq.SWAP), atol=1e-06)

def test_replace_swaps_bidirectional_edge_kept_s4_4():
    """Line 352: bidirectional edge -> SWAP kept as-is."""
    q0, q1 = cirq.LineQubit.range(2)
    graph = nx.DiGraph()
    graph.add_edge(q0, q1)
    graph.add_edge(q1, q0)
    router = cirq.RouteCQC(graph)
    swap = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap)
    routing_swaps = {swap}
    result = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    ops = list(result.all_operations())
    assert len(ops) == 1
    assert ops[0] == swap
    assert isinstance(ops[0].gate, cirq.SwapPowGate)

def test_replace_swaps_no_edge_kept_s4_5():
    """Line 352: no edge at all -> SWAP kept as-is (has_forward ^ has_reverse is False)."""
    q0, q1 = cirq.LineQubit.range(2)
    graph = nx.DiGraph()
    router = cirq.RouteCQC(graph)
    swap = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap)
    routing_swaps = {swap}
    result = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    ops = list(result.all_operations())
    assert len(ops) == 1
    assert ops[0] == swap

def test_replace_swaps_preserves_tags_s4_6():
    """Lines 339-349: tags on the original SWAP are transferred to decomposed ops."""
    q0, q1 = cirq.LineQubit.range(2)
    graph = _make_directed_graph()
    router = cirq.RouteCQC(graph)
    tag = cirq.RoutingSwapTag()
    swap = cirq.SWAP(q0, q1).with_tags(tag)
    circuit = cirq.Circuit(swap)
    routing_swaps = {swap}
    result = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    ops = list(result.all_operations())
    assert len(ops) == 7
    for op in ops:
        assert tag in op.tags

def test_replace_swaps_mixed_circuit_s4_7():
    """Combined: routing swap decomposed, non-routing op untouched."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = _make_directed_graph()
    router = cirq.RouteCQC(graph)
    routing_swap = cirq.SWAP(q0, q1)
    other_op = cirq.X(q2)
    circuit = cirq.Circuit([routing_swap, other_op])
    routing_swaps = {routing_swap}
    result = router._replace_swaps_with_directional_decomposition(circuit, routing_swaps)
    ops = list(result.all_operations())
    assert len(ops) == 8
    assert cirq.X(q2) in ops
    assert routing_swap not in ops

# === Segment 5 ===
import networkx as nx
import pytest
import cirq

def test_route_circuit_deep_context_unrolls_circuit_ops_s5_1():
    """Line 211: context.deep is True triggers unroll_circuit_op."""
    q = cirq.LineQubit.range(4)
    device_graph = nx.Graph([(q[0], q[1]), (q[1], q[2]), (q[2], q[3])])
    router = cirq.RouteCQC(device_graph)
    inner = cirq.FrozenCircuit(cirq.CNOT(q[0], q[1]))
    circuit_op = cirq.CircuitOperation(inner).with_tags('<mapped_circuit_op>')
    circuit = cirq.Circuit(circuit_op)
    context = cirq.TransformerContext(deep=True)
    routed, initial_map, swap_map = router.route_circuit(circuit, context=context)
    assert not any((isinstance(op.untagged, cirq.CircuitOperation) for op in routed.all_operations()))
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            q1, q2 = op.qubits
            assert device_graph.has_edge(q1, q2) or device_graph.has_edge(q2, q1)
    assert set(initial_map.keys()) == {q[0], q[1]}

def test_route_circuit_directed_graph_replaces_swaps_s5_2():
    """Line 244: routing_swaps non-empty and device_graph is directed."""
    q = cirq.LineQubit.range(4)
    device_graph = nx.DiGraph([(q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])])
    assert nx.is_directed(device_graph)
    router = cirq.RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]), cirq.CNOT(q[1], q[3]))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    assert not any((isinstance(op.gate, cirq.SwapPowGate) and op.gate.exponent == 1 for op in routed.all_operations()))
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2 and isinstance(op.gate, cirq.CNotPowGate):
            q1, q2 = op.qubits
            assert device_graph.has_edge(q1, q2)
    assert set(initial_map.keys()) == set(q)
    assert set(swap_map.keys()) == set(q)

def test_route_circuit_directed_graph_no_swaps_needed_s5_3():
    """Directed graph but no swaps inserted -> else branch (final_circuit = routed_circuit)."""
    q = cirq.LineQubit.range(4)
    device_graph = nx.DiGraph([(q[0], q[1]), (q[1], q[2]), (q[2], q[3]), (q[3], q[0])])
    router = cirq.RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]), cirq.CNOT(q[1], q[2]), cirq.CNOT(q[2], q[3]))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    assert not any((isinstance(op.gate, cirq.SwapPowGate) and op.gate.exponent == 1 for op in routed.all_operations()))
    assert set(initial_map.keys()) == set(q)
    assert set(swap_map.keys()) == set(q)
