# === Segment 0 ===
from types import SimpleNamespace
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations, mapping_manager, ops

def _fixed_mapper(mapping):
    return SimpleNamespace(initial_mapping=lambda _: dict(mapping))

def _routing_tags(operation):
    return [tag for tag in operation.tags if isinstance(tag, ops.RoutingSwapTag)]

def _logical_final_order(logical_qubits, initial_mapping, final_mapping):
    return [final_mapping[initial_mapping[q]] for q in logical_qubits]

def test_disjoint_nc2_combinations_returns_only_disjoint_pairs_in_input_order_s0_1():
    pairs = [(0, 1), (2, 3), (1, 2), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5)), ((1, 2), (4, 5))]
    assert all((set(first).isdisjoint(second) for first, second in result))
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_route_cqc_equality_and_repr_round_trip_preserve_graph_s0_2():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.Graph([(q0, q1), (q1, q2)])
    router = RouteCQC(graph)
    equal_router = RouteCQC(graph.copy())
    different_graph = graph.copy()
    different_graph.add_node(cirq.LineQubit(3))
    assert router == equal_router
    assert not router == RouteCQC(different_graph)
    representation = repr(router)
    assert representation.startswith('cirq.RouteCQC(nx.Graph(')
    rebuilt = eval(representation, {'cirq': cirq, 'nx': nx})
    assert rebuilt == router
    assert nx.utils.graphs_equal(rebuilt.device_graph, graph)

def test_get_one_and_two_qubit_ops_as_timesteps_respects_two_qubit_dependencies_s0_3():
    a, b, c = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.X(a), cirq.CNOT(b, c)]), cirq.Moment([cirq.CNOT(a, b)]), cirq.Moment([cirq.Y(a), cirq.Z(c)]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_qubit_ops == [[cirq.CNOT(b, c)], [cirq.CNOT(a, b)], []]
    assert single_qubit_ops == [[cirq.X(a)], [cirq.Z(c)], [cirq.Y(a)]]
    assert sum(map(len, two_qubit_ops)) == 2
    assert sum(map(len, single_qubit_ops)) == 3

def test_multiqubit_measurement_timestep_handling_and_terminal_routing_s0_4():
    logical = list(cirq.LineQubit.range(3))
    physical = list(cirq.GridQubit.rect(1, 3))
    graph = nx.path_graph(physical)
    mapping = dict(zip(logical, physical))
    terminal_measurement = cirq.measure(*logical, key='readout')
    terminal_circuit = cirq.Circuit(terminal_measurement)
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(terminal_circuit)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[terminal_measurement]]
    routed, initial_mapping, final_mapping = RouteCQC(graph).route_circuit(terminal_circuit, initial_mapper=_fixed_mapper(mapping))
    assert list(routed.all_operations()) == [cirq.measure(*physical, key='readout')]
    assert initial_mapping == mapping
    assert final_mapping == {q: q for q in physical}
    default_measurement = cirq.measure(*logical)
    intermediate = cirq.Circuit(cirq.Moment([default_measurement]), cirq.Moment([cirq.X(logical[0])]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(intermediate)
    assert two_qubit_ops == [[]]
    assert single_qubit_ops == [[cirq.measure(logical[0]), cirq.measure(logical[1]), cirq.measure(logical[2]), cirq.X(logical[0])]]

def test_intermediate_custom_key_multiqubit_measurement_is_rejected_s0_5():
    qubits = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(*qubits, key='custom')]), cirq.Moment([cirq.X(qubits[0])]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits with a custom key'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_route_circuit_rejects_nonmeasurement_operations_over_two_qubits_s0_6():
    logical = cirq.LineQubit.range(3)
    physical = cirq.GridQubit.rect(1, 3)
    graph = nx.path_graph(physical)
    circuit = cirq.Circuit(cirq.CCX(*logical))
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        RouteCQC(graph).route_circuit(circuit, initial_mapper=_fixed_mapper(dict(zip(logical, physical))))

def test_routing_inserts_expected_lookahead_swap_and_preserves_complex_state_s0_7():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.path_graph(physical)
    mapping = dict(zip(logical, physical))
    circuit = cirq.Circuit(cirq.rx(0.37)(logical[0]), cirq.ry(-0.29)(logical[1]), cirq.XPowGate(exponent=0.31, global_shift=-0.5)(logical[2]), cirq.CNOT(logical[0], logical[2]), cirq.CZ(logical[1], logical[2]), cirq.rz(0.23)(logical[0]))
    router = RouteCQC(graph)
    routed, initial_mapping, final_mapping = router.route_circuit(circuit, initial_mapper=_fixed_mapper(mapping), lookahead_radius=8, tag_inserted_swaps=True)
    tagged_swaps = [op for op in routed.all_operations() if op.untagged.gate == cirq.SWAP and _routing_tags(op)]
    assert len(tagged_swaps) == 1
    assert len(_routing_tags(tagged_swaps[0])) == 1
    assert initial_mapping == mapping
    assert final_mapping == {physical[0]: physical[0], physical[1]: physical[2], physical[2]: physical[1]}
    assert all((graph.has_edge(*op.qubits) for op in routed.all_operations() if cirq.num_qubits(op) == 2))
    expected_state = cirq.final_state_vector(circuit, qubit_order=logical, dtype=np.complex128)
    actual_state = cirq.final_state_vector(routed, qubit_order=_logical_final_order(logical, initial_mapping, final_mapping), dtype=np.complex128)
    assert np.isclose(np.vdot(actual_state, actual_state).real, 1.0, atol=1e-12)
    cirq.testing.assert_allclose_up_to_global_phase(actual_state, expected_state, atol=1e-08)
    called_result = router(circuit, initial_mapper=_fixed_mapper(mapping), lookahead_radius=8, tag_inserted_swaps=True)
    assert called_result == routed

def test_public_routing_on_directed_graph_decomposes_inserted_swap_s0_8():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.DiGraph([(physical[0], physical[1]), (physical[1], physical[2])])
    mapping = dict(zip(logical, physical))
    circuit = cirq.Circuit(cirq.ry(0.43)(logical[0]), cirq.rx(-0.17)(logical[2]), cirq.CNOT(logical[0], logical[2]))
    routed, initial_mapping, final_mapping = RouteCQC(graph).route_circuit(circuit, initial_mapper=_fixed_mapper(mapping), tag_inserted_swaps=True)
    operations = list(routed.all_operations())
    assert sum((op.untagged.gate == cirq.SWAP for op in operations)) == 0
    assert sum((op.untagged.gate == cirq.CNOT for op in operations)) == 4
    tagged_decomposition_ops = [op for op in operations if _routing_tags(op)]
    assert len(tagged_decomposition_ops) == 7
    assert all((len(_routing_tags(op)) == 1 for op in tagged_decomposition_ops))
    assert all((graph.has_edge(*op.qubits) for op in operations if op.untagged.gate == cirq.CNOT))
    assert initial_mapping == mapping
    assert set(final_mapping) == set(physical)
    assert set(final_mapping.values()) == set(physical)
    expected_state = cirq.final_state_vector(circuit, qubit_order=logical, dtype=np.complex128)
    actual_state = cirq.final_state_vector(routed, qubit_order=_logical_final_order(logical, initial_mapping, final_mapping), dtype=np.complex128)
    cirq.testing.assert_allclose_up_to_global_phase(actual_state, expected_state, atol=1e-08)

def test_directional_swap_decomposition_handles_forward_and_reverse_edges_s0_9():
    q0, q1 = cirq.LineQubit.range(2)
    routing_tag = ops.RoutingSwapTag()
    tagged_swap = cirq.SWAP(q0, q1).with_tags('inserted', routing_tag)
    for ctrl, target in ((q0, q1), (q1, q0)):
        graph = nx.DiGraph([(ctrl, target)])
        result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(cirq.Circuit(tagged_swap), {tagged_swap})
        expected_untagged = [cirq.CNOT(ctrl, target), cirq.H(ctrl), cirq.H(target), cirq.CNOT(ctrl, target), cirq.H(ctrl), cirq.H(target), cirq.CNOT(ctrl, target)]
        expected = [op.with_tags('inserted', routing_tag) for op in expected_untagged]
        assert list(result.all_operations()) == expected
        assert all((op.tags == tagged_swap.tags for op in result.all_operations()))
        assert np.allclose(cirq.unitary(result), cirq.unitary(cirq.Circuit(cirq.SWAP(q0, q1))), atol=1e-08)

def test_directional_swap_replacement_leaves_nonrouting_and_bidirectional_swaps_s0_10():
    q0, q1, q2 = cirq.LineQubit.range(3)
    graph = nx.DiGraph([(q0, q1), (q1, q0)])
    bidirectional_swap = cirq.SWAP(q0, q1).with_tags('routing')
    no_edge_swap = cirq.SWAP(q1, q2).with_tags('routing')
    nonrouting_swap = cirq.SWAP(q0, q1).with_tags('user')
    circuit = cirq.Circuit(bidirectional_swap, no_edge_swap, nonrouting_swap)
    result = RouteCQC(graph)._replace_swaps_with_directional_decomposition(circuit, {bidirectional_swap, no_edge_swap})
    assert list(result.all_operations()) == [bidirectional_swap, no_edge_swap, nonrouting_swap]

def test_initial_candidate_swaps_uses_undirected_view_of_directed_device_s0_11():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.DiGraph([(physical[0], physical[1]), (physical[2], physical[1])])
    mm = mapping_manager.MappingManager(graph, dict(zip(logical, physical)))
    i0, i1, i2 = [mm.logical_qid_to_int[q] for q in logical]
    candidates = RouteCQC._initial_candidate_swaps(mm, [(i0, i2)])
    assert {frozenset(swap) for swap in candidates} == {frozenset((i0, i1)), frozenset((i1, i2))}
    assert len(candidates) == 2

def test_brute_force_strategy_moves_furthest_pair_along_shortest_path_s0_12():
    logical = cirq.NamedQubit.range(4, prefix='l')
    physical = cirq.LineQubit.range(4)
    mm = mapping_manager.MappingManager(nx.path_graph(physical), dict(zip(logical, physical)))
    i0, i1, i2, i3 = [mm.logical_qid_to_int[q] for q in logical]
    swaps = RouteCQC._brute_force_strategy(mm, [[(i0, i2), (i0, i3)]], timestep=0)
    assert swaps == ((i0, i1), (i0, i2))
    assert len(swaps) == mm.dist_on_device(i0, i3, undirected=True) - 1
    for swap in swaps:
        mm.apply_swap(*swap)
    assert mm.dist_on_device(i0, i3, undirected=True) == 1

def test_route_falls_back_to_brute_force_and_tags_inserted_swap_s0_13(monkeypatch):
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    mm = mapping_manager.MappingManager(nx.path_graph(physical), dict(zip(logical, physical)))

    def no_choice(cls, manager, two_qubit_ops_ints, timestep, lookahead_radius):
        return None
    monkeypatch.setattr(RouteCQC, '_choose_single_swap', classmethod(no_choice))
    monkeypatch.setattr(RouteCQC, '_choose_pair_of_swaps', classmethod(no_choice))
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_qubit_ops=[[cirq.CNOT(logical[0], logical[2])]], single_qubit_ops=[[cirq.X(logical[1])]], lookahead_radius=1, tag_inserted_swaps=True)
    assert len(routed_ops) == 1
    assert len(routed_ops[0]) == 3
    assert routed_ops[0][0] == cirq.X(physical[1])
    inserted_swap = routed_ops[0][1]
    assert inserted_swap.untagged == cirq.SWAP(physical[0], physical[1])
    assert len(_routing_tags(inserted_swap)) == 1
    assert inserted_swaps == {inserted_swap}
    assert routed_ops[0][2] == cirq.CNOT(physical[1], physical[2])
    logical_zero_int = mm.logical_qid_to_int[logical[0]]
    final_physical_int = mm.logical_to_physical[logical_zero_int]
    assert mm.int_to_physical_qid[final_physical_int] == physical[1]

# === Segment 1 ===
from types import SimpleNamespace
import cirq
import networkx as nx
import numpy as np
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, mapping_manager

def _fixed_mapper_s1(mapping):
    return SimpleNamespace(initial_mapping=lambda _: dict(mapping))

def _logical_final_order_s1(logical_qubits, initial_mapping, final_mapping):
    return [final_mapping[initial_mapping[q]] for q in logical_qubits]

def test_deep_context_unrolls_three_qubit_circuit_operation_before_routing_s1_1():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.path_graph(physical)
    mapping = dict(zip(logical, physical))
    inner = cirq.FrozenCircuit(cirq.CNOT(logical[0], logical[1]), cirq.CNOT(logical[1], logical[2]))
    circuit = cirq.Circuit(cirq.CircuitOperation(inner))
    router = RouteCQC(graph)
    for deep in (False, True):
        with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits\\.'):
            router.route_circuit(circuit, initial_mapper=_fixed_mapper_s1(mapping), context=cirq.TransformerContext(deep=deep))
    explicitly_unrolled = cirq.Circuit(inner.all_operations())
    routed, initial_mapping, final_mapping = router.route_circuit(explicitly_unrolled, initial_mapper=_fixed_mapper_s1(mapping), context=cirq.TransformerContext(deep=True))
    assert list(routed.all_operations()) == [cirq.CNOT(physical[0], physical[1]), cirq.CNOT(physical[1], physical[2])]
    assert initial_mapping == mapping
    assert final_mapping == {q: q for q in physical}

def test_default_line_mapper_routes_embeddable_line_without_swaps_and_preserves_state_s1_2():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.path_graph(physical)
    circuit = cirq.Circuit(cirq.H(logical[0]), cirq.rx(0.21)(logical[1]), cirq.CNOT(logical[0], logical[1]), cirq.CNOT(logical[1], logical[2]))
    routed, initial_mapping, final_mapping = RouteCQC(graph).route_circuit(circuit)
    assert set(initial_mapping) == set(logical)
    assert set(initial_mapping.values()) == set(physical)
    assert len(set(initial_mapping.values())) == len(logical)
    assert final_mapping == {physical[0]: physical[1], physical[1]: physical[0], physical[2]: physical[2]}
    swap_operations = [op for op in routed.all_operations() if op.untagged.gate == cirq.SWAP]
    assert len(swap_operations) == 1
    assert frozenset(swap_operations[0].qubits) == frozenset(physical[:2])
    assert all((graph.has_edge(*op.qubits) for op in routed.all_operations() if cirq.num_qubits(op) == 2))
    expected_state = cirq.final_state_vector(circuit, qubit_order=logical, dtype=np.complex128)
    actual_state = cirq.final_state_vector(routed, qubit_order=_logical_final_order_s1(logical, initial_mapping, final_mapping), dtype=np.complex128)
    assert np.isclose(np.linalg.norm(actual_state), 1.0, atol=1e-12)
    cirq.testing.assert_allclose_up_to_global_phase(actual_state, expected_state, atol=1e-08)

def test_cost_returns_lexicographic_distance_metrics_and_restores_mapping_s1_3():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    graph = nx.path_graph(physical)
    mm = mapping_manager.MappingManager(graph, dict(zip(logical, physical)))
    i0, i1, i2 = [mm.logical_qid_to_int[q] for q in logical]
    original_logical_to_physical = np.array(mm.logical_to_physical, copy=True)
    original_physical_to_logical = np.array(mm.physical_to_logical, copy=True)
    timestep_ops = [(i0, i2), (i0, i1)]
    unchanged_cost = RouteCQC._cost(mm, (), timestep_ops)
    swap_cost = RouteCQC._cost(mm, ((i0, i1),), timestep_ops)
    assert unchanged_cost == (2, 3)
    assert swap_cost == (1, 2)
    np.testing.assert_array_equal(mm.logical_to_physical, original_logical_to_physical)
    np.testing.assert_array_equal(mm.physical_to_logical, original_physical_to_logical)

def test_choose_optimal_swap_resolves_with_lookahead_and_reports_unresolved_tie_s1_4():
    logical = cirq.NamedQubit.range(3, prefix='l')
    physical = cirq.LineQubit.range(3)
    mm = mapping_manager.MappingManager(nx.path_graph(physical), dict(zip(logical, physical)))
    i0, i1, i2 = [mm.logical_qid_to_int[q] for q in logical]
    swap_left = ((i0, i1),)
    swap_right = ((i1, i2),)
    original_logical_to_physical = np.array(mm.logical_to_physical, copy=True)
    original_physical_to_logical = np.array(mm.physical_to_logical, copy=True)
    unresolved = RouteCQC._choose_optimal_swap(mm, [[(i0, i2)], [(i0, i2)]], timestep=0, lookahead_radius=1, sigma=[swap_left, swap_right])
    assert unresolved is None
    resolved = RouteCQC._choose_optimal_swap(mm, [[(i0, i2)], [(i1, i2)]], timestep=0, lookahead_radius=2, sigma=[swap_left, swap_right])
    assert resolved == swap_right
    end_of_circuit_tie = RouteCQC._choose_optimal_swap(mm, [[(i0, i2)]], timestep=0, lookahead_radius=2, sigma=[swap_left, swap_right])
    assert end_of_circuit_tie == swap_left
    np.testing.assert_array_equal(mm.logical_to_physical, original_logical_to_physical)
    np.testing.assert_array_equal(mm.physical_to_logical, original_physical_to_logical)

def test_choose_single_and_pair_of_swaps_use_candidate_costs_s1_5():
    logical3 = cirq.NamedQubit.range(3, prefix='a')
    physical3 = cirq.LineQubit.range(3)
    mm3 = mapping_manager.MappingManager(nx.path_graph(physical3), dict(zip(logical3, physical3)))
    a0, a1, a2 = [mm3.logical_qid_to_int[q] for q in logical3]
    chosen_single = RouteCQC._choose_single_swap(mm3, [[(a0, a2)], [(a1, a2)]], timestep=0, lookahead_radius=2)
    assert len(chosen_single) == 1
    assert frozenset(chosen_single[0]) == frozenset((a1, a2))
    logical4 = cirq.NamedQubit.range(4, prefix='b')
    physical4 = cirq.LineQubit.range(4)
    mm4 = mapping_manager.MappingManager(nx.path_graph(physical4), dict(zip(logical4, physical4)))
    b0, b1, b2, b3 = [mm4.logical_qid_to_int[q] for q in logical4]
    chosen_pair = RouteCQC._choose_pair_of_swaps(mm4, [[(b0, b2), (b1, b3)]], timestep=0, lookahead_radius=1)
    assert len(chosen_pair) == 2
    assert {frozenset(swap) for swap in chosen_pair} == {frozenset((b0, b1)), frozenset((b2, b3))}
    assert set(chosen_pair[0]).isdisjoint(chosen_pair[1])
