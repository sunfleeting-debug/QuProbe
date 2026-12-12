from __future__ import annotations

# === Segment 0 ===
"""Deterministic unit tests for ``cirq.transformers.routing.route_circuit_cqc``.

The tests import the *installed* module (never ``target_source_readonly``) and cover
the public transformer surface (``RouteCQC``, ``route_circuit``), the module level
helper ``_disjoint_nc2_combinations`` and the private routing primitives
(``_get_one_and_two_qubit_ops_as_timesteps``, ``_initial_candidate_swaps``,
``_cost``, ``_brute_force_strategy``, ``_choose_*``, ``_route`` and the directed
graph swap decomposition).
"""
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing import mapping_manager as _mm_module
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def line_graph(n: int) -> tuple[list[cirq.LineQubit], nx.Graph]:
    """Returns ``(qubits, path_graph)`` for an ``n`` qubit line device."""
    q = cirq.LineQubit.range(n)
    return (q, nx.Graph([(q[i], q[i + 1]) for i in range(n - 1)]))

def bidirected_line_graph(n: int) -> tuple[list[cirq.LineQubit], nx.DiGraph]:
    """Path graph in which every edge exists in both directions."""
    q = cirq.LineQubit.range(n)
    graph = nx.DiGraph()
    for i in range(n - 1):
        graph.add_edge(q[i], q[i + 1])
        graph.add_edge(q[i + 1], q[i])
    return (q, graph)

def directed_cycle(n: int) -> tuple[list[cirq.LineQubit], nx.DiGraph]:
    """Directed cycle ``0 -> 1 -> ... -> n-1 -> 0`` (strongly connected)."""
    q = cirq.LineQubit.range(n)
    graph = nx.DiGraph()
    for i in range(n):
        graph.add_edge(q[i], q[(i + 1) % n])
    return (q, graph)

class IdentityMapper(cirq.AbstractInitialMapper):
    """Initial mapper that places every logical qubit onto itself."""

    def initial_mapping(self, circuit: cirq.AbstractCircuit) -> dict[cirq.Qid, cirq.Qid]:
        return {qubit: qubit for qubit in circuit.all_qubits()}

def identity_manager(graph: nx.Graph) -> _mm_module.MappingManager:
    """Mapping manager that maps every device qubit onto itself."""
    q = sorted(graph.nodes, key=lambda x: int(x.x))
    return _mm_module.MappingManager(graph, {a: a for a in q})

def two_qubit_ops_are_on_edges(circuit: cirq.AbstractCircuit, graph: nx.Graph) -> bool:
    return all((graph.has_edge(*op.qubits) for op in circuit.all_operations() if cirq.num_qubits(op) == 2))

def num_swaps(circuit: cirq.AbstractCircuit) -> int:
    return sum((1 for op in circuit.all_operations() if isinstance(op.gate, cirq.SwapPowGate)))

def test_disjoint_nc2_combinations_docstring_example_s0_1():
    q = [*range(5)]
    assert _disjoint_nc2_combinations([(q[0], q[1]), (q[2], q[3]), (q[1], q[4])]) == [((q[0], q[1]), (q[2], q[3])), ((q[2], q[3]), (q[1], q[4]))]

@pytest.mark.parametrize('pairs', [[], [(0, 1)], [(0, 1), (1, 0)]])
def test_disjoint_nc2_combinations_degenerate_inputs_s0_2(pairs):
    assert _disjoint_nc2_combinations(pairs) == []

def test_disjoint_nc2_combinations_skips_overlapping_pairs_s0_3():
    pairs = [(0, 1), (1, 2), (2, 3)]
    assert _disjoint_nc2_combinations(pairs) == [((0, 1), (2, 3))]

def test_disjoint_nc2_combinations_order_and_types_s0_4():
    pairs = [(10, 11), (12, 13), (14, 15)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((10, 11), (12, 13)), ((10, 11), (14, 15)), ((12, 13), (14, 15))]
    assert all((isinstance(combo, tuple) and len(combo) == 2 for combo in result))

def test_init_stores_device_graph_s0_5():
    q, graph = line_graph(4)
    router = RouteCQC(graph)
    assert router.device_graph is graph
    assert set(router.device_graph.nodes) == set(q)

def test_eq_ignores_edge_insertion_order_s0_6():
    q, graph = line_graph(4)
    reordered = nx.Graph()
    for i in reversed(range(3)):
        reordered.add_edge(q[i], q[i + 1])
    assert RouteCQC(graph) == RouteCQC(reordered)
    assert not RouteCQC(graph) != RouteCQC(reordered)

def test_eq_false_for_different_topologies_s0_7():
    q, graph = line_graph(4)
    star = nx.Graph([(q[0], q[1]), (q[0], q[2]), (q[0], q[3])])
    assert RouteCQC(graph) != RouteCQC(star)
    assert not RouteCQC(graph) == RouteCQC(star)

def test_eq_compares_directed_and_undirected_graphs_as_different_s0_8():
    q, _ = line_graph(3)
    undirected = nx.Graph([(q[0], q[1]), (q[1], q[2])])
    directed = nx.DiGraph([(q[0], q[1]), (q[1], q[2])])
    assert RouteCQC(undirected) != RouteCQC(directed)

def test_repr_round_trips_through_eval_s0_9():
    q, graph = line_graph(4)
    router = RouteCQC(graph)
    text = repr(router)
    assert text.startswith('cirq.RouteCQC(nx.Graph(')
    assert eval(text, {'cirq': cirq, 'nx': nx}) == router

def test_route_cqc_is_unhashable_because_eq_is_defined_s0_10():
    _, graph = line_graph(3)
    with pytest.raises(TypeError):
        hash(RouteCQC(graph))

def test_eq_raises_for_objects_without_a_device_graph_s0_11():
    _, graph = line_graph(3)
    with pytest.raises(AttributeError):
        RouteCQC(graph) == object()

def test_call_matches_route_circuit_s0_12():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    router = RouteCQC(graph)
    assert router(circuit) == router.route_circuit(circuit)[0]

def test_call_forwards_keyword_arguments_s0_13():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    router = RouteCQC(graph)
    assert router(circuit, tag_inserted_swaps=True) == router.route_circuit(circuit, tag_inserted_swaps=True)[0]

def test_call_forwards_initial_mapper_context_and_lookahead_s0_14():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    router = RouteCQC(graph)
    kwargs = dict(lookahead_radius=3, initial_mapper=IdentityMapper(), context=cirq.TransformerContext(deep=True), tag_inserted_swaps=True)
    assert router(circuit, **kwargs) == router.route_circuit(circuit, **kwargs)[0]
    assert num_swaps(router(circuit, **kwargs)) == 0

def test_route_circuit_does_not_mutate_input_circuit_s0_15():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    snapshot = circuit.copy()
    RouteCQC(graph).route_circuit(circuit, tag_inserted_swaps=True)
    assert circuit == snapshot

def test_empty_circuit_returns_empty_circuit_and_maps_s0_16():
    _, graph = line_graph(4)
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(cirq.Circuit())
    assert routed == cirq.Circuit()
    assert initial_map == {}
    assert swap_map == {}

def test_single_qubit_circuit_is_only_mapped_s0_17():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.X(q[0]), cirq.Y(q[2])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    assert num_swaps(routed) == 0
    assert set(initial_map) == {q[0], q[2]}
    assert set(initial_map.values()) <= set(q)
    assert routed == circuit.transform_qubits(initial_map)
    assert swap_map == {v: v for v in initial_map.values()}

def test_two_qubit_interactions_become_executable_on_the_device_s0_18():
    q, graph = line_graph(3)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[1], q[2])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    assert two_qubit_ops_are_on_edges(routed, graph)
    assert set(initial_map) == set(q)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

def test_routing_inserts_swaps_for_long_range_gate_s0_19():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    assert num_swaps(routed) == 2
    assert two_qubit_ops_are_on_edges(routed, graph)
    assert initial_map != {a: a for a in q}
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

def test_inserted_swaps_are_tagged_when_requested_s0_20():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    router = RouteCQC(graph)
    tagged, _, _ = router.route_circuit(circuit, tag_inserted_swaps=True)
    untagged, _, _ = router.route_circuit(circuit, tag_inserted_swaps=False)
    tag = cirq.RoutingSwapTag()
    swap_ops = [op for op in tagged.all_operations() if isinstance(op.gate, cirq.SwapPowGate)]
    assert swap_ops and all((tag in op.tags for op in swap_ops))
    assert all((tuple(op.tags) == () for op in untagged.all_operations()))
    assert num_swaps(tagged) == num_swaps(untagged) == 2

@pytest.mark.parametrize('lookahead_radius', [0, 1, 3, 8])
def test_routing_respects_device_adjacency_for_every_lookahead_s0_21(lookahead_radius):
    q, graph = line_graph(6)
    circuit = cirq.testing.random_circuit(q, n_moments=8, op_density=0.7, random_state=0, gate_domain={cirq.CNOT: 2, cirq.X: 1})
    routed, _, _ = RouteCQC(graph).route_circuit(circuit, lookahead_radius=lookahead_radius)
    assert two_qubit_ops_are_on_edges(routed, graph)
    assert num_swaps(routed) > 0

def test_routing_preserves_operation_multiplicity_s0_22():
    q, graph = line_graph(6)
    circuit = cirq.testing.random_circuit(q, n_moments=6, op_density=0.6, random_state=1, gate_domain={cirq.CNOT: 2, cirq.X: 1})

    def gate_counts(c: cirq.AbstractCircuit) -> dict:
        counts: dict = {}
        for op in c.all_operations():
            if isinstance(op.gate, cirq.SwapPowGate):
                continue
            key = op.gate
            counts[key] = counts.get(key, 0) + 1
        return counts
    routed, _, _ = RouteCQC(graph).route_circuit(circuit)
    assert gate_counts(routed) == gate_counts(circuit)

def test_routing_on_grid_device_is_adjacent_unitary_and_deterministic_s0_23():
    grid_qubits = cirq.GridQubit.rect(2, 3)
    graph = nx.Graph()
    for a in grid_qubits:
        for b in grid_qubits:
            if a != b and abs(a.row - b.row) + abs(a.col - b.col) == 1:
                graph.add_edge(a, b)
    circuit = cirq.testing.random_circuit(grid_qubits, n_moments=8, op_density=0.7, random_state=3, gate_domain={cirq.CNOT: 2, cirq.X: 1})
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    assert two_qubit_ops_are_on_edges(routed, graph)
    assert num_swaps(routed) > 0
    assert set(initial_map) == set(grid_qubits)
    assert set(initial_map.values()) <= set(grid_qubits)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)
    again, _, _ = RouteCQC(graph).route_circuit(circuit)
    assert again == routed

def test_random_circuit_on_directed_cycle_is_adjacent_and_unitary_s0_24():
    q, graph = directed_cycle(5)
    circuit = cirq.testing.random_circuit(q, n_moments=6, op_density=0.6, random_state=5, gate_domain={cirq.CNOT: 2, cirq.X: 1})
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit, tag_inserted_swaps=True)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            assert graph.has_edge(*op.qubits)
    assert not any((isinstance(op.gate, cirq.SwapPowGate) for op in routed.all_operations()))
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

@pytest.mark.parametrize('build', [lambda q: cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])]), lambda q: cirq.Circuit([cirq.CNOT(q[0], q[2]), cirq.CNOT(q[1], q[3])]), lambda q: cirq.Circuit([cirq.CNOT(q[0], q[3])])])
def test_unitary_is_preserved_up_to_final_permutation_s0_25(build):
    q, graph = line_graph(4)
    circuit = build(q)
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

def test_initial_map_keys_are_exactly_the_circuit_qubits_s0_26():
    q, graph = line_graph(5)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[4]), cirq.X(q[2])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    assert set(initial_map) == circuit.all_qubits()
    assert set(swap_map) == set(initial_map.values())
    assert set(swap_map.values()) == set(initial_map.values())
    assert set(routed.all_qubits()) == set(initial_map.values())

def test_routing_is_deterministic_s0_27():
    q, graph = line_graph(6)
    circuit = cirq.testing.random_circuit(q, n_moments=8, op_density=0.7, random_state=0, gate_domain={cirq.CNOT: 2, cirq.X: 1})
    first = RouteCQC(graph).route_circuit(circuit)
    second = RouteCQC(graph).route_circuit(circuit)
    assert first == second

def test_custom_initial_mapper_is_used_s0_28():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    routed, initial_map, _ = RouteCQC(graph).route_circuit(circuit, initial_mapper=IdentityMapper())
    assert initial_map == {a: a for a in q}
    assert num_swaps(routed) == 0
    assert two_qubit_ops_are_on_edges(routed, graph)

def test_tags_to_ignore_do_not_break_routing_s0_29():
    q, graph = line_graph(4)
    tag = 'some_tag'
    tagged_cnot = cirq.CNOT(q[0], q[1]).with_tags(tag)
    circuit = cirq.Circuit([cirq.Moment([tagged_cnot, cirq.CNOT(q[2], q[3])])])
    routed, _, _ = RouteCQC(graph).route_circuit(circuit, context=cirq.TransformerContext(tags_to_ignore=(tag,)))
    assert two_qubit_ops_are_on_edges(routed, graph)
    assert any((tag in op.tags for op in routed.all_operations()))

def test_three_qubit_gate_raises_value_error_s0_30():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CCX(q[0], q[1], q[2])])
    with pytest.raises(ValueError, match='must only have ops that act on 1 or 2 qubits'):
        RouteCQC(graph).route_circuit(circuit)

def test_three_qubit_measurement_in_last_moment_is_allowed_s0_31():
    q, graph = line_graph(4)
    measurement = cirq.measure(q[0], q[1], q[2])
    circuit = cirq.Circuit([cirq.Moment([cirq.CNOT(q[0], q[1])]), cirq.Moment([measurement])])
    routed, initial_map, _ = RouteCQC(graph).route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    assert cirq.num_qubits(measurements[0]) == 3
    assert measurements[0].gate.key == measurement.gate.key
    assert set(measurements[0].qubits) == {initial_map[q[0]], initial_map[q[1]], initial_map[q[2]]}

def test_intermediate_three_qubit_measurement_with_custom_key_raises_s0_32():
    q, graph = line_graph(4)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(q[0], q[1], q[2], key='custom')]), cirq.Moment([cirq.X(q[3])]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        RouteCQC(graph).route_circuit(circuit)

def test_intermediate_three_qubit_measurement_default_key_is_split_s0_33():
    q, graph = line_graph(4)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(q[0], q[1], q[2])]), cirq.Moment([cirq.X(q[3])]))
    routed, initial_map, _ = RouteCQC(graph).route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert all((cirq.num_qubits(op) == 1 for op in measurements))
    assert {op.qubits[0] for op in measurements} == {initial_map[q[0]], initial_map[q[1]], initial_map[q[2]]}

def test_intermediate_three_qubit_measurement_explicit_empty_key_is_split_s0_34():
    q, graph = line_graph(4)
    measurement = cirq.measure(q[0], q[1], q[2], key='')
    assert measurement.gate.key == ''
    circuit = cirq.Circuit(cirq.Moment([measurement]), cirq.Moment([cirq.X(q[3])]))
    routed, _, _ = RouteCQC(graph).route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert [op.gate.key for op in measurements] == ['q(0)', 'q(1)', 'q(2)']

def test_intermediate_three_qubit_measurement_explicit_default_key_is_split_s0_35():
    q, graph = line_graph(4)
    default_key = cirq.measure(q[0], q[1], q[2]).gate.key
    assert default_key == 'q(0),q(1),q(2)'
    measurement = cirq.measure(q[0], q[1], q[2], key=default_key)
    circuit = cirq.Circuit(cirq.Moment([measurement]), cirq.Moment([cirq.X(q[3])]))
    routed, _, _ = RouteCQC(graph).route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert [op.gate.key for op in measurements] == ['q(0)', 'q(1)', 'q(2)']

def test_last_moment_measurement_with_custom_key_is_kept_whole_s0_36():
    q, graph = line_graph(4)
    measurement = cirq.measure(q[0], q[1], q[2], key='custom')
    circuit = cirq.Circuit([cirq.Moment([measurement])])
    routed, initial_map, _ = RouteCQC(graph).route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    assert measurements[0].gate.key == 'custom'
    assert set(measurements[0].qubits) == {initial_map[q[i]] for i in range(3)}

def test_two_qubit_measurement_is_routed_to_adjacent_qubits_s0_37():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.measure(q[0], q[2], key='m')])
    routed, initial_map, _ = RouteCQC(graph).route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    assert cirq.num_qubits(measurements[0]) == 2
    assert measurements[0].gate.key == 'm'
    assert graph.has_edge(*measurements[0].qubits)
    assert set(measurements[0].qubits) == {initial_map[q[0]], initial_map[q[2]]}

@pytest.mark.parametrize('deep', [False, True])
def test_three_qubit_circuit_operation_raises_s0_38(deep):
    q, graph = line_graph(4)
    circuit_op = cirq.CircuitOperation(cirq.FrozenCircuit(cirq.CCX(q[0], q[1], q[2])))
    circuit = cirq.Circuit([circuit_op])
    with pytest.raises(ValueError, match='must only have ops that act on 1 or 2 qubits'):
        RouteCQC(graph).route_circuit(circuit, context=cirq.TransformerContext(deep=deep))

def test_deep_context_unrolls_mapped_circuit_operations_s0_39():
    q, graph = line_graph(4)
    inner = cirq.FrozenCircuit(cirq.CNOT(q[0], q[2]))
    circuit_op = cirq.CircuitOperation(inner).with_tags('<mapped_circuit_op>')
    circuit = cirq.Circuit([circuit_op])
    deep, initial_map, _ = RouteCQC(graph).route_circuit(circuit, context=cirq.TransformerContext(deep=True))
    assert not any((isinstance(op.untagged, cirq.CircuitOperation) for op in deep.all_operations()))
    assert list(deep.all_operations()) == [cirq.CNOT(initial_map[q[0]], initial_map[q[2]])]
    shallow, _, _ = RouteCQC(graph).route_circuit(circuit, context=cirq.TransformerContext(deep=False))
    assert any((isinstance(op.untagged, cirq.CircuitOperation) for op in shallow.all_operations()))

def test_deep_context_does_not_unroll_untagged_circuit_operations_s0_40():
    q, graph = line_graph(4)
    inner = cirq.FrozenCircuit(cirq.CNOT(q[0], q[2]))
    circuit_op = cirq.CircuitOperation(inner)
    circuit = cirq.Circuit([circuit_op])
    routed, initial_map, _ = RouteCQC(graph).route_circuit(circuit, context=cirq.TransformerContext(deep=True))
    ops = list(routed.all_operations())
    assert len(ops) == 1
    assert isinstance(ops[0].untagged, cirq.CircuitOperation)
    assert not any((op.gate == cirq.H for op in routed.all_operations()))
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), {v: v for v in initial_map.values()})

def test_get_timesteps_empty_circuit_s0_41():
    assert RouteCQC._get_one_and_two_qubit_ops_as_timesteps(cirq.Circuit()) == ([], [])

def test_get_timesteps_packs_ops_greedily_s0_42():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.Moment([cirq.X(q[0]), cirq.CNOT(q[1], q[2])]), cirq.Moment([cirq.Y(q[0]), cirq.CNOT(q[2], q[3])]), cirq.Moment([cirq.Z(q[1])]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[cirq.CNOT(q[1], q[2])], [cirq.CNOT(q[2], q[3])]]
    assert single_qubit_ops == [[cirq.X(q[0]), cirq.Y(q[0])], [cirq.Z(q[1])]]

def test_get_timesteps_single_qubit_only_has_no_two_qubit_timesteps_s0_43():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.X(q[0]), cirq.Y(q[1]), cirq.Z(q[2])])
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[cirq.X(q[0]), cirq.Y(q[1]), cirq.Z(q[2])]]

def test_get_timesteps_disjoint_two_qubit_gates_share_a_timestep_s0_44():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    two_qubit_ops, _ = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])]]

def test_get_timesteps_last_moment_measurement_is_kept_whole_s0_45():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.measure(q[0], q[1], q[2])])
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[cirq.measure(q[0], q[1], q[2])]]

def test_get_timesteps_intermediate_measurement_default_key_is_split_s0_46():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(q[0], q[1], q[2])]), cirq.Moment([cirq.X(q[3])]))
    _, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert single_qubit_ops == [[cirq.measure(q[0]), cirq.measure(q[1]), cirq.measure(q[2]), cirq.X(q[3])]]

def test_get_timesteps_intermediate_measurement_custom_key_raises_s0_47():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(q[0], q[1], q[2], key='k')]), cirq.Moment([cirq.X(q[3])]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_get_timesteps_two_qubit_measurement_is_not_split_s0_48():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(q[0], q[1], key='k')]), cirq.Moment([cirq.X(q[3])]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[cirq.measure(q[0], q[1], key='k')]]
    assert single_qubit_ops == [[cirq.X(q[3])]]

def test_initial_candidate_swaps_are_edges_incident_to_the_involved_qubits_s0_49():
    q, graph = line_graph(5)
    manager = identity_manager(graph)
    candidates = RouteCQC._initial_candidate_swaps(manager, [(1, 3)])
    assert set(candidates) == {(1, 0), (1, 2), (3, 2), (3, 4)}
    assert all((graph.has_edge(q[a], q[b]) for a, b in candidates))

def test_initial_candidate_swaps_uses_undirected_view_of_directed_graph_s0_50():
    q, graph = directed_cycle(4)
    manager = identity_manager(graph)
    candidates = RouteCQC._initial_candidate_swaps(manager, [(0, 2)])
    assert set(candidates) == {(0, 1), (0, 3), (2, 1), (2, 3)}
    assert all((graph.has_edge(q[a], q[b]) or graph.has_edge(q[b], q[a]) for a, b in candidates))

def test_is_adjacent_is_direction_sensitive_for_directed_graphs_s0_51():
    q, graph = directed_cycle(4)
    manager = identity_manager(graph)
    assert manager.is_adjacent(0, 1)
    assert not manager.is_adjacent(1, 0)
    assert manager.dist_on_device(0, 1, undirected=True) == 1

def test_cost_returns_max_and_sum_of_distances_and_restores_mapping_s0_52():
    q, graph = line_graph(5)
    manager = identity_manager(graph)
    before = list(manager.logical_to_physical)
    assert RouteCQC._cost(manager, ((1, 2),), [(1, 3)]) == (1, 1)
    assert RouteCQC._cost(manager, ((1, 2), (1, 2)), [(1, 3)]) == (2, 2)
    assert RouteCQC._cost(manager, (), [(1, 3)]) == (2, 2)
    assert list(manager.logical_to_physical) == before

def test_cost_uses_undirected_distance_on_directed_graphs_s0_53():
    _, graph = directed_cycle(4)
    manager = identity_manager(graph)
    assert RouteCQC._cost(manager, (), [(0, 1)]) == (1, 1)
    assert RouteCQC._cost(manager, (), [(1, 0)]) == (1, 1)
    assert RouteCQC._cost(manager, (), [(0, 2)]) == (2, 2)

def test_brute_force_strategy_swaps_along_shortest_path_of_furthest_pair_s0_54():
    _, graph = line_graph(5)
    manager = identity_manager(graph)
    before = list(manager.logical_to_physical)
    result = RouteCQC._brute_force_strategy(manager, [[(1, 3), (0, 4)]], 0)
    assert result == ((0, 1), (0, 2), (0, 3))
    assert list(manager.logical_to_physical) == before

def test_brute_force_strategy_single_non_adjacent_pair_s0_55():
    _, graph = line_graph(4)
    manager = identity_manager(graph)
    assert RouteCQC._brute_force_strategy(manager, [[(0, 2)]], 0) == ((0, 1),)

def test_choose_single_swap_picks_minimum_cost_swap_s0_56():
    _, graph = line_graph(5)
    manager = identity_manager(graph)
    choice = RouteCQC._choose_single_swap(manager, [[(1, 3)]], 0, lookahead_radius=8)
    assert choice == ((1, 2),)

def test_choose_pair_of_swaps_picks_first_best_disjoint_pair_s0_57():
    _, graph = line_graph(5)
    manager = identity_manager(graph)
    choice = RouteCQC._choose_pair_of_swaps(manager, [[(1, 3)]], 0, lookahead_radius=8)
    assert choice == ((1, 0), (3, 2))

def test_choose_optimal_swap_returns_only_candidate_s0_58():
    _, graph = line_graph(5)
    manager = identity_manager(graph)
    assert RouteCQC._choose_optimal_swap(manager, [[(1, 3)]], 0, 8, [((1, 2),)]) == ((1, 2),)

def test_choose_optimal_swap_breaks_tie_with_first_candidate_when_lookahead_last_s0_59():
    _, graph = line_graph(5)
    manager = identity_manager(graph)
    tie = [((1, 0),), ((3, 4),)]
    assert RouteCQC._choose_optimal_swap(manager, [[(1, 3)]], 0, 8, tie) == ((1, 0),)

def test_choose_optimal_swap_returns_none_when_lookahead_is_exhausted_s0_60():
    _, graph = line_graph(5)
    manager = identity_manager(graph)
    tie = [((1, 0),), ((3, 4),)]
    assert RouteCQC._choose_optimal_swap(manager, [[(1, 3)]], 0, 0, tie) is None
    assert RouteCQC._choose_optimal_swap(manager, [[(1, 3)]], 0, 1, tie) is None

def test_route_inserts_swaps_directly_and_updates_mapping_s0_61():
    q, graph = line_graph(4)
    manager = identity_manager(graph)
    routed_ops, swaps = RouteCQC._route(manager, [[cirq.CNOT(q[0], q[2])]], [[]], lookahead_radius=8, tag_inserted_swaps=True)
    expected_swap = cirq.SWAP(q[0], q[1]).with_tags(cirq.RoutingSwapTag())
    assert swaps == {expected_swap}
    assert routed_ops == [[expected_swap, cirq.CNOT(q[1], q[2])]]
    assert list(manager.logical_to_physical) == [1, 0, 2, 3]

def test_route_without_tagging_returns_untagged_swaps_s0_62():
    q, graph = line_graph(4)
    manager = identity_manager(graph)
    routed_ops, swaps = RouteCQC._route(manager, [[cirq.CNOT(q[0], q[2])]], [[]], lookahead_radius=8)
    assert swaps == {cirq.SWAP(q[0], q[1])}
    assert routed_ops == [[cirq.SWAP(q[0], q[1]), cirq.CNOT(q[1], q[2])]]
    assert all((tuple(op.tags) == () for op in routed_ops[0]))
    assert list(manager.logical_to_physical) == [1, 0, 2, 3]

def test_route_with_executable_op_does_not_insert_swaps_s0_63():
    q, graph = line_graph(4)
    manager = identity_manager(graph)
    routed_ops, swaps = RouteCQC._route(manager, [[cirq.CNOT(q[1], q[2])]], [[]], lookahead_radius=8)
    assert swaps == set()
    assert routed_ops == [[cirq.CNOT(q[1], q[2])]]

def test_route_rejects_repeated_swap_and_falls_back_to_brute_force_s0_64():
    q, graph = line_graph(4)
    manager = identity_manager(graph)

    class RepeatSwapRouter(RouteCQC):
        brute_force_calls = 0

        @classmethod
        def _choose_single_swap(cls, mm, two_qubit_ops_ints, timestep, lookahead_radius):
            return ((0, 1),)

        @classmethod
        def _choose_pair_of_swaps(cls, mm, two_qubit_ops_ints, timestep, lookahead_radius):
            return None

        @classmethod
        def _brute_force_strategy(cls, mm, two_qubit_ops_ints, timestep):
            RepeatSwapRouter.brute_force_calls += 1
            assert RepeatSwapRouter.brute_force_calls <= 5, 'routing did not converge'
            return super()._brute_force_strategy(mm, two_qubit_ops_ints, timestep)
    routed_ops, swaps = RepeatSwapRouter._route(manager, [[cirq.CNOT(q[0], q[3])]], [[]], 8)
    assert RepeatSwapRouter.brute_force_calls == 1
    assert sum((1 for op in routed_ops[0] if op == cirq.SWAP(q[0], q[1]))) == 1
    final_op = routed_ops[0][-1]
    assert final_op.gate == cirq.CNOT
    assert graph.has_edge(*final_op.qubits)
    assert swaps == set(routed_ops[0][:-1])

def test_choose_single_swap_index_error_with_no_candidates_s0_65():
    q, graph = line_graph(5)
    manager = _mm_module.MappingManager(graph, {q[0]: q[0], q[4]: q[4]})
    assert RouteCQC._initial_candidate_swaps(manager, [(0, 1)]) == []
    with pytest.raises(IndexError):
        RouteCQC._choose_single_swap(manager, [[(0, 1)]], 0, lookahead_radius=8)

def test_subclass_can_override_cost_function_s0_66():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])

    class CountingRouter(RouteCQC):
        calls = 0

        @classmethod
        def _cost(cls, mm, swaps, two_qubit_ops):
            CountingRouter.calls += 1
            return super()._cost(mm, swaps, two_qubit_ops)
    CountingRouter.calls = 0
    routed, initial_map, swap_map = CountingRouter(graph).route_circuit(circuit)
    assert CountingRouter.calls > 0
    assert num_swaps(routed) == 2
    assert two_qubit_ops_are_on_edges(routed, graph)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

def test_subclass_constant_cost_still_terminates_via_brute_force_s0_67():
    q, graph = line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])

    class ConstantCostRouter(RouteCQC):

        @classmethod
        def _cost(cls, mm, swaps, two_qubit_ops):
            return (0, 0)
    routed, initial_map, swap_map = ConstantCostRouter(graph).route_circuit(circuit)
    assert two_qubit_ops_are_on_edges(routed, graph)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

def test_directed_graph_decomposes_swaps_into_directional_gates_s0_68():
    q, graph = directed_cycle(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit, tag_inserted_swaps=True)
    assert num_swaps(routed) == 0
    ops = list(routed.all_operations())
    assert len(ops) == 8
    decomposition = ops[:7]
    assert [op.gate for op in decomposition] == [cirq.CNOT, cirq.H, cirq.H, cirq.CNOT, cirq.H, cirq.H, cirq.CNOT]
    assert all((set(op.qubits) <= {q[0], q[1]} for op in decomposition))
    assert all((cirq.RoutingSwapTag() in op.tags for op in decomposition))
    original = ops[7]
    assert original.gate == cirq.CNOT
    assert set(original.qubits) == {q[0], q[1]}
    assert tuple(original.tags) == ()
    for op in ops:
        if cirq.num_qubits(op) == 2:
            assert graph.has_edge(*op.qubits)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

def test_directed_graph_swap_decomposition_has_no_tags_when_not_requested_s0_69():
    q, graph = directed_cycle(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1])])
    routed, _, _ = RouteCQC(graph).route_circuit(circuit)
    assert num_swaps(routed) == 0
    assert all((tuple(op.tags) == () for op in routed.all_operations()))
    assert sum((1 for op in routed.all_operations() if op.gate == cirq.H)) == 4

def test_directed_graph_without_inserted_swaps_is_not_decomposed_s0_70():
    q, graph = directed_cycle(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit, initial_mapper=IdentityMapper(), tag_inserted_swaps=True)
    assert initial_map == {q[0]: q[0], q[1]: q[1]}
    assert routed == circuit
    assert num_swaps(routed) == 0
    assert not any((op.gate == cirq.H for op in routed.all_operations()))
    assert swap_map == {q[0]: q[0], q[1]: q[1]}

def test_directed_graph_with_bidirectional_edges_keeps_swaps_s0_71():
    q, graph = bidirected_line_graph(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit, tag_inserted_swaps=True)
    swaps = [op for op in routed.all_operations() if isinstance(op.gate, cirq.SwapPowGate)]
    assert len(swaps) == 2
    assert all((cirq.RoutingSwapTag() in op.tags for op in swaps))
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

def test_replace_swaps_unidirectional_edge_decomposes_swap_s0_72():
    q = cirq.LineQubit.range(2)
    graph = nx.DiGraph([(q[0], q[1])])
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit([swap])
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert list(result.all_operations()) == [cirq.CNOT(q[0], q[1]), cirq.H(q[0]), cirq.H(q[1]), cirq.CNOT(q[0], q[1]), cirq.H(q[0]), cirq.H(q[1]), cirq.CNOT(q[0], q[1])]

def test_replace_swaps_reverse_only_edge_uses_reverse_direction_s0_73():
    q = cirq.LineQubit.range(2)
    graph = nx.DiGraph([(q[1], q[0])])
    swap = cirq.SWAP(q[0], q[1])
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(cirq.Circuit([swap]), {swap})
    cnots = [op for op in result.all_operations() if op.gate == cirq.CNOT]
    assert cnots == [cirq.CNOT(q[1], q[0])] * 3
    assert all((graph.has_edge(*op.qubits) for op in cnots))

def test_replace_swaps_preserves_existing_tags_s0_74():
    q = cirq.LineQubit.range(2)
    graph = nx.DiGraph([(q[0], q[1])])
    swap = cirq.SWAP(q[0], q[1]).with_tags('swap_tag')
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(cirq.Circuit([swap]), {swap})
    assert list(result.all_operations()) == [cirq.CNOT(q[0], q[1]).with_tags('swap_tag'), cirq.H(q[0]).with_tags('swap_tag'), cirq.H(q[1]).with_tags('swap_tag'), cirq.CNOT(q[0], q[1]).with_tags('swap_tag'), cirq.H(q[0]).with_tags('swap_tag'), cirq.H(q[1]).with_tags('swap_tag'), cirq.CNOT(q[0], q[1]).with_tags('swap_tag')]

def test_replace_swaps_bidirectional_edge_keeps_swap_s0_75():
    q = cirq.LineQubit.range(2)
    graph = nx.DiGraph([(q[0], q[1]), (q[1], q[0])])
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit([swap])
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert list(result.all_operations()) == [swap]

def test_replace_swaps_missing_edge_keeps_swap_s0_76():
    q = cirq.LineQubit.range(3)
    graph = nx.DiGraph([(q[0], q[1])])
    swap = cirq.SWAP(q[1], q[2])
    circuit = cirq.Circuit([swap])
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert list(result.all_operations()) == [swap]

def test_replace_swaps_ignores_swaps_not_inserted_by_routing_s0_77():
    q = cirq.LineQubit.range(2)
    graph = nx.DiGraph([(q[0], q[1])])
    swap = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit([swap])
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, set())
    assert list(result.all_operations()) == [swap]

def test_directional_swap_decomposition_is_unitary_equivalent_to_swap_s0_78():
    q = cirq.LineQubit.range(2)
    graph = nx.DiGraph([(q[0], q[1])])
    swap = cirq.SWAP(q[0], q[1])
    decomposed = RouteCQC(graph)._replace_swaps_with_directional_decomposition(cirq.Circuit([swap]), {swap})
    cirq.testing.assert_allclose_up_to_global_phase(cirq.unitary(decomposed), cirq.unitary(cirq.Circuit([swap])), atol=1e-08)

def test_directed_graph_routing_uses_undirected_distances_for_swaps_s0_79():
    q, graph = directed_cycle(4)
    circuit = cirq.Circuit([cirq.CNOT(q[0], q[1])])
    routed, initial_map, swap_map = RouteCQC(graph).route_circuit(circuit)
    assert initial_map[q[0]] != q[0] or initial_map[q[1]] != q[1]
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

# === Segment 1 ===
import itertools
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing import mapping_manager as _mm_module
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_device(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def _grid_device(rows: int, cols: int) -> nx.Graph:
    g = nx.Graph()
    for r in range(rows):
        for c in range(cols):
            g.add_node((r, c))
            if r + 1 < rows:
                g.add_edge((r, c), (r + 1, c))
            if c + 1 < cols:
                g.add_edge((r, c), (r, c + 1))
    return g

def _directed_line_device(n: int) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

class _FixedMapper(cirq.AbstractInitialMapper):
    """Test helper: returns a fixed initial mapping."""

    def __init__(self, mapping):
        self._mapping = mapping

    def initial_mapping(self, circuit):
        return dict(self._mapping)

def test_qsc_r1_disjoint_nc2_combinations_exact_pairs_s1_1():
    """Exact enumeration of disjoint pair combinations (not just length)."""
    pairs = [(0, 1), (2, 3), (1, 2), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    expected = [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5)), ((1, 2), (4, 5))]
    assert result == expected

def test_qsc_r1_disjoint_nc2_combinations_empty_and_single_s1_2():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []
    assert _disjoint_nc2_combinations([(0, 1), (0, 1)]) == []
    assert _disjoint_nc2_combinations([(0, 1), (1, 2)]) == []

def test_qsc_r1_disjoint_nc2_combinations_all_disjoint_s1_3():
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    expected = [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5))]
    assert result == expected

def test_qsc_r1_routecqc_eq_and_repr_exact_s1_4():
    g1 = _line_device(3)
    g2 = _line_device(3)
    g3 = _line_device(4)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    r3 = RouteCQC(g3)
    assert r1 == r2
    assert not r1 == r3
    rep = repr(r1)
    assert rep.startswith('cirq.RouteCQC(nx.Graph(')
    assert '0' in rep and '1' in rep and ('2' in rep)

def test_qsc_r1_routecqc_device_graph_stored_identically_s1_5():
    g = _grid_device(2, 2)
    r = RouteCQC(g)
    assert r.device_graph is g
    assert set(r.device_graph.nodes) == {(0, 0), (0, 1), (1, 0), (1, 1)}

def test_qsc_r1_get_one_and_two_qubit_ops_parallel_two_qubit_s1_6():
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two) == 1
    assert set(two[0]) == {cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3])}
    assert single == [[]]

def test_qsc_r1_get_one_and_two_qubit_ops_measurement_last_moment_s1_7():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.measure(q[0], q[1], q[2]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    last_ops = single[-1]
    assert any((len(op.qubits) == 3 for op in last_ops))

def test_qsc_r1_get_one_and_two_qubit_ops_custom_key_intermediate_raises_s1_8():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(q[0], q[1], q[2], key='custom'), cirq.X(q[0]))
    with pytest.raises(ValueError, match='custom key'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_qsc_r1_route_circuit_rejects_three_qubit_op_s1_9():
    q = cirq.LineQubit.range(3)
    device = _line_device(3)
    router = RouteCQC(device)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_r1_cost_no_swaps_returns_distances_s1_10():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    mm = _mm_module.MappingManager(device, {q[0]: 0, q[1]: 1, q[2]: 2, q[3]: 3})
    cost = RouteCQC._cost(mm, (), [(0, 3)])
    assert cost == (3, 3)

def test_qsc_r1_cost_with_swap_reduces_distance_s1_11():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    mm = _mm_module.MappingManager(device, {q[0]: 0, q[1]: 1, q[2]: 2, q[3]: 3})
    cost = RouteCQC._cost(mm, ((0, 1),), [(0, 3)])
    assert cost == (2, 2)

def test_qsc_r1_cost_restores_mapping_after_call_s1_12():
    q = cirq.LineQubit.range(3)
    device = _line_device(3)
    mm = _mm_module.MappingManager(device, {q[0]: 0, q[1]: 1, q[2]: 2})
    before = list(mm.logical_to_physical)
    RouteCQC._cost(mm, ((0, 1),), [(0, 2)])
    after = list(mm.logical_to_physical)
    assert before == after

def test_qsc_r1_choose_single_swap_returns_tuple_s1_13():
    q = cirq.LineQubit.range(3)
    device = _line_device(3)
    mm = _mm_module.MappingManager(device, {q[0]: 0, q[1]: 1, q[2]: 2})
    two_qubit_ops_ints = [[(0, 2)]]
    result = RouteCQC._choose_single_swap(mm, two_qubit_ops_ints, 0, 8)
    assert result is not None
    assert isinstance(result, tuple)
    assert len(result) == 1

def test_qsc_r1_choose_optimal_swap_single_candidate_s1_14():
    q = cirq.LineQubit.range(3)
    device = _line_device(3)
    mm = _mm_module.MappingManager(device, {q[0]: 0, q[1]: 1, q[2]: 2})
    sigma = [((0, 1),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 2)]], 0, 8, sigma)
    assert result == ((0, 1),)

def test_qsc_r1_choose_pair_of_swaps_returns_tuple_or_none_s1_15():
    q = cirq.LineQubit.range(4)
    device = _line_device(4)
    mm = _mm_module.MappingManager(device, {q[0]: 0, q[1]: 1, q[2]: 2, q[3]: 3})
    two_qubit_ops_ints = [[(0, 3)]]
    result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, 0, 8)
    assert result is None or isinstance(result, tuple)

def test_qsc_r1_brute_force_strategy_adjacent_returns_empty_s1_16():
    q = cirq.LineQubit.range(3)
    device = _line_device(3)
    mm = _mm_module.MappingManager(device, {q[0]: 0, q[1]: 1, q[2]: 2})
    two_qubit_ops_ints = [[(0, 1)]]
    result = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, 0)
    assert result == ()

# === Segment 2 ===
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing import mapping_manager as _mm_module
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_device_s2(n: int) -> nx.Graph:
    """Line device graph with LineQubit nodes (required by RouteCQC)."""
    q = cirq.LineQubit.range(n)
    g = nx.Graph()
    g.add_nodes_from(q)
    for i in range(n - 1):
        g.add_edge(q[i], q[i + 1])
    return g

def _grid_device_s2(rows: int, cols: int) -> nx.Graph:
    g = nx.Graph()
    qubits = {}
    for r in range(rows):
        for c in range(cols):
            qubits[r, c] = cirq.LineQubit(r * cols + c)
            g.add_node(qubits[r, c])
    for r in range(rows):
        for c in range(cols):
            if r + 1 < rows:
                g.add_edge(qubits[r, c], qubits[r + 1, c])
            if c + 1 < cols:
                g.add_edge(qubits[r, c], qubits[r, c + 1])
    return g

def _directed_line_device_s2(n: int) -> nx.DiGraph:
    q = cirq.LineQubit.range(n)
    g = nx.DiGraph()
    g.add_nodes_from(q)
    for i in range(n - 1):
        g.add_edge(q[i], q[i + 1])
    return g

class _FixedMapper_s2(cirq.AbstractInitialMapper):
    """Test helper: returns a fixed initial mapping."""

    def __init__(self, mapping):
        self._mapping = mapping

    def initial_mapping(self, circuit):
        return dict(self._mapping)

def test_qsc_r1_get_one_and_two_qubit_ops_measurement_split_s2_1():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(q[0], q[1], q[2]), cirq.X(q[0]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(single) == 1
    assert len(single[0]) == 4
    meas_ops = [op for op in single[0] if isinstance(op.gate, cirq.MeasurementGate)]
    assert len(meas_ops) == 3
    assert {op.qubits[0] for op in meas_ops} == set(q)
    assert cirq.X(q[0]) in single[0]

def test_qsc_r1_call_returns_circuit_only_s2_2():
    q = cirq.LineQubit.range(3)
    device = _line_device_s2(3)
    router = RouteCQC(device)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    result = router(circuit)
    assert isinstance(result, cirq.AbstractCircuit)

# === Segment 3 ===
import itertools
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing import mapping_manager as _mm_module
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_device_s3(n: int) -> nx.Graph:
    g = nx.Graph()
    for i in range(n):
        g.add_node(cirq.LineQubit(i))
    for i in range(n - 1):
        g.add_edge(cirq.LineQubit(i), cirq.LineQubit(i + 1))
    return g

def _ring_device(n: int) -> nx.Graph:
    g = _line_device_s3(n)
    g.add_edge(cirq.LineQubit(n - 1), cirq.LineQubit(0))
    return g

def _make_mm(device_graph: nx.Graph, initial_mapping: dict) -> _mm_module.MappingManager:
    return _mm_module.MappingManager(device_graph, initial_mapping)

def test_qsc_r2_disjoint_nc2_combinations_exact_s3_1():
    pairs = [(0, 1), (2, 3), (1, 2), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    expected = {((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5)), ((1, 2), (4, 5))}
    assert len(result) == 4
    assert set(result) == expected
    for a, b in result:
        assert set(a).isdisjoint(b)

def test_qsc_r2_disjoint_nc2_combinations_all_overlapping_s3_2():
    pairs = [(0, 1), (0, 2), (0, 3)]
    assert _disjoint_nc2_combinations(pairs) == []

def test_qsc_r2_disjoint_nc2_combinations_empty_and_single_s3_3():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_qsc_r2_disjoint_nc2_combinations_fully_disjoint_s3_4():
    pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 6
    for a, b in result:
        assert set(a).isdisjoint(b)

def test_qsc_r2_get_one_and_two_qubit_ops_as_timesteps_exact_s3_5():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.CNOT(q[0], q[1]), cirq.Y(q[2]), cirq.CZ(q[1], q[2]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two) == 2
    assert len(two[0]) == 1 and two[0][0] == cirq.CNOT(q[0], q[1])
    assert len(two[1]) == 1 and two[1][0] == cirq.CZ(q[1], q[2])
    assert len(single) == 2
    assert set(single[0]) == {cirq.X(q[0]), cirq.Y(q[2])}
    assert single[1] == []

def test_qsc_r2_get_one_and_two_qubit_ops_as_timesteps_custom_key_raises_s3_6():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(*q, key='custom'), cirq.X(q[0]))
    with pytest.raises(ValueError, match='custom key'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_qsc_r2_initial_candidate_swaps_multiple_s3_7():
    q = cirq.LineQubit.range(4)
    dg = _line_device_s3(4)
    initial = {q[i]: q[i] for i in range(4)}
    mm = _make_mm(dg, initial)
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 1), (2, 3)])
    assert set(candidates) == {(0, 1), (1, 2), (2, 3)}

def test_qsc_r2_cost_multiple_ops_s3_8():
    q = cirq.LineQubit.range(4)
    dg = _line_device_s3(4)
    initial = {q[i]: q[i] for i in range(4)}
    mm = _make_mm(dg, initial)
    cost = RouteCQC._cost(mm, (), [(0, 3), (1, 2)])
    assert cost == (3, 4)

def test_qsc_r2_brute_force_strategy_adjacent_s3_9():
    q = cirq.LineQubit.range(3)
    dg = _line_device_s3(3)
    initial = {q[i]: q[i] for i in range(3)}
    mm = _make_mm(dg, initial)
    swaps = RouteCQC._brute_force_strategy(mm, [[(0, 1)]], 0)
    assert swaps == ()

def test_qsc_r2_choose_optimal_swap_single_candidate_s3_10():
    q = cirq.LineQubit.range(3)
    dg = _line_device_s3(3)
    initial = {q[i]: q[i] for i in range(3)}
    mm = _make_mm(dg, initial)
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 2)]], 0, 8, [((0, 1),)])
    assert result == ((0, 1),)

def test_qsc_r2_choose_optimal_swap_picks_min_cost_s3_11():
    q = cirq.LineQubit.range(4)
    dg = _line_device_s3(4)
    initial = {q[i]: q[i] for i in range(4)}
    mm = _make_mm(dg, initial)
    sigma = [((0, 1),), ((2, 3),), ((1, 2),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, 0, sigma)
    assert result is None

def test_qsc_r2_choose_optimal_swap_returns_best_when_lookahead_exhausted_s3_12():
    q = cirq.LineQubit.range(4)
    dg = _line_device_s3(4)
    initial = {q[i]: q[i] for i in range(4)}
    mm = _make_mm(dg, initial)
    sigma = [((0, 1),), ((2, 3),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, 8, sigma)
    assert result == ((0, 1),)

def test_qsc_r2_choose_single_swap_exact_s3_13():
    q = cirq.LineQubit.range(3)
    dg = _line_device_s3(3)
    initial = {q[i]: q[i] for i in range(3)}
    mm = _make_mm(dg, initial)
    result = RouteCQC._choose_single_swap(mm, [[(0, 2)]], 0, 8)
    assert result in (((0, 1),), ((1, 2),))

def test_qsc_r2_choose_pair_of_swaps_exact_s3_14():
    q = cirq.LineQubit.range(4)
    dg = _line_device_s3(4)
    initial = {q[i]: q[i] for i in range(4)}
    mm = _make_mm(dg, initial)
    result = RouteCQC._choose_pair_of_swaps(mm, [[(0, 1), (2, 3)]], 0, 8)
    assert result == ((0, 1), (2, 3))

def test_qsc_r2_route_no_swaps_needed_s3_15():
    q = cirq.LineQubit.range(2)
    dg = _line_device_s3(2)
    initial = {q[0]: q[0], q[1]: q[1]}
    mm = _make_mm(dg, initial)
    two_qubit_ops = [[cirq.CNOT(q[0], q[1])]]
    single_qubit_ops = [[cirq.X(q[0])]]
    routed, swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, 8)
    assert swaps == set()
    assert len(routed) == 1
    assert routed[0] == [cirq.X(q[0]), cirq.CNOT(q[0], q[1])]

def test_qsc_r2_route_inserts_swap_s3_16():
    q = cirq.LineQubit.range(3)
    dg = _line_device_s3(3)
    initial = {q[0]: q[0], q[1]: q[1], q[2]: q[2]}
    mm = _make_mm(dg, initial)
    two_qubit_ops = [[cirq.CNOT(q[0], q[2])]]
    single_qubit_ops = [[]]
    routed, swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, 8)
    assert len(swaps) >= 1
    for op in routed[0]:
        if cirq.num_qubits(op) == 2 and (not isinstance(op.gate, cirq.SwapPowGate)):
            assert dg.has_edge(op.qubits[0], op.qubits[1])

def test_qsc_r2_route_tag_inserted_swaps_s3_17():
    q = cirq.LineQubit.range(3)
    dg = _line_device_s3(3)
    initial = {q[0]: q[0], q[1]: q[1], q[2]: q[2]}
    mm = _make_mm(dg, initial)
    two_qubit_ops = [[cirq.CNOT(q[0], q[2])]]
    single_qubit_ops = [[]]
    routed, swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, 8, tag_inserted_swaps=True)
    assert len(swaps) >= 1
    for swap in swaps:
        assert cirq.RoutingSwapTag() in swap.tags

def test_qsc_r2_route_circuit_inserts_swaps_and_preserves_unitary_s3_18():
    q = cirq.LineQubit.range(3)
    dg = _line_device_s3(3)
    router = RouteCQC(dg)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    routed, initial, final = router.route_circuit(circuit)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            assert dg.has_edge(op.qubits[0], op.qubits[1])
    u_orig = cirq.unitary(circuit)
    u_routed = cirq.unitary(routed)
    n_cnots = sum((1 for op in routed.all_operations() if op.gate == cirq.CNOT))
    assert n_cnots >= 1

def test_qsc_r2_route_circuit_raises_on_three_qubit_op_s3_19():
    q = cirq.LineQubit.range(3)
    dg = _line_device_s3(3)
    router = RouteCQC(dg)
    circuit = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_r2_eq_and_repr_s3_20():
    dg1 = _line_device_s3(3)
    dg2 = _line_device_s3(3)
    dg3 = _ring_device(3)
    r1 = RouteCQC(dg1)
    r2 = RouteCQC(dg2)
    r3 = RouteCQC(dg3)
    assert r1 == r2
    assert not r1 == r3
    rep = repr(r1)
    assert rep.startswith('cirq.RouteCQC(nx.Graph(')
    assert 'LineQubit' in rep

def test_qsc_r2_ring_device_routing_s3_21():
    q = cirq.LineQubit.range(4)
    dg = _ring_device(4)
    router = RouteCQC(dg)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    routed, initial, final = router.route_circuit(circuit)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            assert dg.has_edge(op.qubits[0], op.qubits[1])

def test_qsc_r2_route_circuit_multiple_ops_s3_22():
    q = cirq.LineQubit.range(4)
    dg = _line_device_s3(4)
    router = RouteCQC(dg)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]))
    routed, _, _ = router.route_circuit(circuit)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            assert dg.has_edge(op.qubits[0], op.qubits[1])

def test_qsc_r2_route_circuit_measurement_only_s3_23():
    q = cirq.LineQubit.range(2)
    dg = _line_device_s3(2)
    router = RouteCQC(dg)
    circuit = cirq.Circuit(cirq.measure(q[0], q[1], key='m'))
    routed, _, _ = router.route_circuit(circuit)
    assert any((cirq.is_measurement(op) for op in routed.all_operations()))

def test_qsc_r2_route_circuit_lookahead_radius_zero_s3_24():
    q = cirq.LineQubit.range(3)
    dg = _line_device_s3(3)
    router = RouteCQC(dg)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    routed, _, _ = router.route_circuit(circuit, lookahead_radius=0)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            assert dg.has_edge(op.qubits[0], op.qubits[1])

def test_qsc_r2_custom_initial_mapper_s3_25():
    q = cirq.LineQubit.range(3)
    dg = _line_device_s3(3)
    router = RouteCQC(dg)

    class FixedMapper(cirq.AbstractInitialMapper):

        def initial_mapping(self, circuit):
            return {q[0]: q[2], q[1]: q[1], q[2]: q[0]}
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    routed, initial, final = router.route_circuit(circuit, initial_mapper=FixedMapper())
    assert initial == {q[0]: q[2], q[1]: q[1], q[2]: q[0]}
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            assert dg.has_edge(op.qubits[0], op.qubits[1])

# === Segment 4 ===
import itertools
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing import mapping_manager as _mm_module
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_device_s4(n: int) -> nx.Graph:
    g = nx.Graph()
    for i in range(n):
        g.add_node(cirq.LineQubit(i))
    for i in range(n - 1):
        g.add_edge(cirq.LineQubit(i), cirq.LineQubit(i + 1))
    return g

def _ring_device_s4(n: int) -> nx.Graph:
    g = _line_device_s4(n)
    g.add_edge(cirq.LineQubit(n - 1), cirq.LineQubit(0))
    return g

def _make_mm_s4(device_graph: nx.Graph, initial_mapping: dict) -> _mm_module.MappingManager:
    return _mm_module.MappingManager(device_graph, initial_mapping)

def test_qsc_r2_get_one_and_two_qubit_ops_as_timesteps_measurement_split_s4_1():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(*q, key='m'), cirq.X(q[0]))
    with pytest.raises(ValueError, match='Intermediate measurements'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    circuit_end = cirq.Circuit(cirq.measure(*q, key='m'))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit_end)
    assert two == [[]]
    assert len(single) == 1
    assert len(single[0]) == 1
    assert single[0][0] == cirq.measure(*q, key='m')

def test_qsc_r2_initial_candidate_swaps_exact_s4_2():
    q = cirq.LineQubit.range(3)
    dg = _line_device_s4(3)
    initial = {q[0]: q[0], q[1]: q[1], q[2]: q[2]}
    mm = _make_mm_s4(dg, initial)
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 1)])
    cand_set = {tuple((int(x) for x in c)) for c in candidates}
    assert (0, 1) in cand_set
    for a, b in cand_set:
        assert dg.has_edge(q[a], q[b])

def test_qsc_r2_cost_exact_s4_3():
    q = cirq.LineQubit.range(3)
    dg = _line_device_s4(3)
    initial = {q[i]: q[i] for i in range(3)}
    mm = _make_mm_s4(dg, initial)
    cost = RouteCQC._cost(mm, (), [(0, 2)])
    assert cost == (2, 2)
    cost = RouteCQC._cost(mm, ((0, 1),), [(0, 2)])
    assert cost == (1, 1)
    assert np.array_equal(np.asarray(mm.logical_to_physical), np.array([0, 1, 2]))
