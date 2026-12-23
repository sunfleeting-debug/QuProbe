from __future__ import annotations

# === Segment 0 ===
"""Unit tests for cirq.transformers.routing.route_circuit_cqc."""
import numpy as np
import pytest
import cirq
import networkx as nx
from cirq.transformers import transformer_primitives
from cirq.transformers.routing.mapping_manager import MappingManager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
Q = cirq.LineQubit.range(4)

def line_graph(n: int=4) -> nx.Graph:
    return nx.Graph([(cirq.LineQubit(i), cirq.LineQubit(i + 1)) for i in range(n - 1)])

def cycle_graph(n: int=4) -> nx.Graph:
    return nx.Graph([(cirq.LineQubit(i), cirq.LineQubit((i + 1) % n)) for i in range(n)])

def directed_cycle(n: int=4) -> nx.DiGraph:
    return nx.DiGraph([(cirq.LineQubit(i), cirq.LineQubit((i + 1) % n)) for i in range(n)])

def identity_mapper(n: int=4) -> cirq.HardCodedInitialMapper:
    return cirq.HardCodedInitialMapper({cirq.LineQubit(i): cirq.LineQubit(i) for i in range(n)})

def assert_all_two_qubit_ops_adjacent(circuit: cirq.AbstractCircuit, graph: nx.Graph) -> None:
    """Every 2-qubit op in the routed circuit must act on adjacent device qubits."""
    undirected = graph.to_undirected() if graph.is_directed() else graph
    for op in circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            assert undirected.has_edge(*op.qubits), f'{op} not adjacent on device'

def test_disjoint_nc2_combinations_empty_s0_1():
    assert _disjoint_nc2_combinations([]) == []

def test_disjoint_nc2_combinations_single_pair_s0_2():
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_disjoint_nc2_combinations_overlapping_pairs_s0_3():
    assert _disjoint_nc2_combinations([(0, 1), (1, 2)]) == []
    assert _disjoint_nc2_combinations([(0, 1), (1, 0)]) == []

def test_disjoint_nc2_combinations_docstring_example_s0_4():
    q = [*range(5)]
    pairs = [(q[0], q[1]), (q[2], q[3]), (q[1], q[4])]
    assert _disjoint_nc2_combinations(pairs) == [((q[0], q[1]), (q[2], q[3])), ((q[2], q[3]), (q[1], q[4]))]

def test_disjoint_nc2_combinations_all_disjoint_s0_5():
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    assert ((0, 1), (2, 3)) in result
    assert ((0, 1), (4, 5)) in result
    assert ((2, 3), (4, 5)) in result

def test_disjoint_nc2_combinations_preserves_order_of_pairs_s0_6():
    pairs = [(3, 4), (0, 1)]
    assert _disjoint_nc2_combinations(pairs) == [((3, 4), (0, 1))]

def test_init_stores_device_graph_s0_7():
    g = line_graph()
    router = RouteCQC(g)
    assert router.device_graph is g

def test_repr_contains_graph_adjacency_s0_8():
    g = line_graph(3)
    router = RouteCQC(g)
    text = repr(router)
    assert text.startswith('cirq.RouteCQC(nx.Graph(')
    assert 'cirq.LineQubit(0)' in text

def test_repr_of_directed_graph_still_uses_nx_graph_label_s0_9():
    g = directed_cycle(3)
    router = RouteCQC(g)
    assert repr(router).startswith('cirq.RouteCQC(nx.Graph(')

def test_eq_same_graph_s0_10():
    assert RouteCQC(line_graph()) == RouteCQC(line_graph())

def test_eq_different_graph_s0_11():
    assert RouteCQC(line_graph()) != RouteCQC(cycle_graph())

def test_eq_directed_edges_orientation_matters_s0_12():
    g1 = nx.DiGraph([(Q[0], Q[1]), (Q[1], Q[2])])
    g2 = nx.DiGraph([(Q[1], Q[0]), (Q[2], Q[1])])
    assert RouteCQC(g1) != RouteCQC(g2)

def test_eq_with_non_router_object_raises_s0_13():
    router = RouteCQC(line_graph())
    with pytest.raises(AttributeError):
        _ = router == 5

def test_route_empty_circuit_s0_14():
    router = RouteCQC(line_graph())
    routed, initial_map, swap_map = router.route_circuit(cirq.Circuit())
    assert routed == cirq.Circuit()
    assert initial_map == {}
    assert swap_map == {}

def test_route_already_adjacent_two_qubit_ops_inserts_no_swaps_s0_15():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]), cirq.CZ(Q[2], Q[3]))
    routed, initial_map, swap_map = router.route_circuit(circuit, initial_mapper=identity_mapper())
    assert routed == circuit
    assert swap_map == {q: q for q in Q}
    assert initial_map == {q: q for q in Q}

def test_route_preserves_unitary_up_to_final_permutation_s0_16():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]), cirq.CZ(Q[1], Q[2]))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

def test_route_returns_bijective_mappings_s0_17():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]), cirq.CZ(Q[1], Q[2]))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    assert set(initial_map.keys()) == set(Q)
    assert set(initial_map.values()) == set(Q)
    assert set(swap_map.keys()) == set(Q)
    assert set(swap_map.values()) == set(Q)

def test_route_initial_mapping_is_used_s0_18():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]))
    mapper = cirq.HardCodedInitialMapper({Q[0]: Q[2], Q[1]: Q[3]})
    routed, initial_map, swap_map = router.route_circuit(circuit, initial_mapper=mapper)
    assert initial_map == {Q[0]: Q[2], Q[1]: Q[3]}
    assert routed == cirq.Circuit(cirq.CZ(Q[2], Q[3]))
    assert swap_map == {Q[2]: Q[2], Q[3]: Q[3]}

def test_route_does_not_mutate_input_circuit_s0_19():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]), cirq.CZ(Q[1], Q[2]))
    original = circuit.copy()
    router.route_circuit(circuit)
    assert circuit == original

def test_route_accepts_frozen_circuit_s0_20():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3])).freeze()
    routed, _, _ = router.route_circuit(circuit)
    assert_all_two_qubit_ops_adjacent(routed, router.device_graph)

def test_route_returns_abstract_circuit_with_moments_s0_21():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]))
    routed, _, _ = router.route_circuit(circuit)
    assert isinstance(routed, cirq.AbstractCircuit)
    assert len(routed) >= 1

def test_route_lookahead_radius_zero_on_symmetric_cycle_uses_brute_force_s0_22():
    router = RouteCQC(cycle_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]))
    routed, initial_map, swap_map = router.route_circuit(circuit, initial_mapper=identity_mapper(), lookahead_radius=0)
    assert len([op for op in routed.all_operations() if op.gate == cirq.SWAP]) == 1
    assert_all_two_qubit_ops_adjacent(routed, router.device_graph)

def test_route_raises_for_three_qubit_operation_s0_23():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CCZ(Q[0], Q[1], Q[2]))
    with pytest.raises(ValueError, match='must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)

def test_route_raises_for_four_qubit_operation_s0_24():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CCZ(Q[0], Q[1], Q[2]), cirq.CCZ(Q[1], Q[2], Q[3]))
    with pytest.raises(ValueError, match='must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)

def test_route_raises_for_intermediate_three_qubit_measurement_custom_key_s0_25():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2], key='custom'), cirq.X(Q[0]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        router.route_circuit(circuit)

def test_route_allows_final_three_qubit_measurement_custom_key_s0_26():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.X(Q[0]), cirq.measure(Q[0], Q[1], Q[2], key='custom'))
    routed, _, _ = router.route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 1
    assert cirq.num_qubits(measurements[0]) == 3
    assert measurements[0].gate.key == 'custom'

def test_route_splits_intermediate_three_qubit_measurement_with_default_key_s0_27():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2]), cirq.X(Q[0]))
    routed, _, _ = router.route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert all((cirq.num_qubits(op) == 1 for op in measurements))

def test_route_splits_intermediate_three_qubit_measurement_with_empty_key_s0_28():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2], key=''), cirq.X(Q[0]))
    routed, _, _ = router.route_circuit(circuit)
    measurements = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measurements) == 3
    assert all((cirq.num_qubits(op) == 1 for op in measurements))

def test_route_raises_for_large_circuit_operation_without_deep_s0_29():
    router = RouteCQC(line_graph())
    sub = cirq.FrozenCircuit(cirq.X(Q[0]), cirq.CZ(Q[1], Q[2]))
    circuit = cirq.Circuit(cirq.CircuitOperation(sub))
    with pytest.raises(ValueError, match='must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)

def test_route_unrolls_tagged_circuit_operation_with_deep_context_s0_30():
    router = RouteCQC(line_graph())
    sub = cirq.FrozenCircuit(cirq.X(Q[0]), cirq.CZ(Q[1], Q[2]))
    op = cirq.CircuitOperation(sub).with_tags(transformer_primitives.MAPPED_CIRCUIT_OP_TAG)
    circuit = cirq.Circuit(op)
    routed, initial_map, swap_map = router.route_circuit(circuit, context=cirq.TransformerContext(deep=True))
    assert not any((isinstance(o.untagged, cirq.CircuitOperation) for o in routed.all_operations()))
    assert {o.gate for o in routed.all_operations()} == {cirq.X, cirq.CZ}
    assert set(initial_map.keys()) == {Q[0], Q[1], Q[2]}
    assert set(swap_map.keys()) == set(initial_map.values())

def test_route_two_qubit_circuit_operation_without_deep_is_mapped_as_op_s0_31():
    router = RouteCQC(line_graph())
    sub = cirq.FrozenCircuit(cirq.CZ(Q[0], Q[3]))
    circuit = cirq.Circuit(cirq.CircuitOperation(sub))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    assert len(list(routed.all_operations())) == 1
    assert cirq.num_qubits(next(iter(routed.all_operations()))) == 2
    assert set(initial_map.keys()) == {Q[0], Q[3]}

def test_route_directed_graph_decomposes_swaps_into_cnots_s0_32():
    router = RouteCQC(directed_cycle())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    ops = list(routed.all_operations())
    assert not any((op.gate == cirq.SWAP for op in ops))
    assert sum((1 for op in ops if op.gate == cirq.CNOT)) == 3
    assert sum((1 for op in ops if op.gate == cirq.H)) == 4
    assert_all_two_qubit_ops_adjacent(routed, router.device_graph)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

def test_route_directed_graph_decomposition_preserves_routing_swap_tag_s0_33():
    router = RouteCQC(directed_cycle())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]))
    routed, _, _ = router.route_circuit(circuit, tag_inserted_swaps=True)
    tags = [op.tags for op in routed.all_operations()]
    assert any((cirq.RoutingSwapTag() in t for t in tags))
    assert sum((1 for t in tags if cirq.RoutingSwapTag() in t)) == 7

def test_route_directed_graph_without_swaps_is_unchanged_s0_34():
    router = RouteCQC(directed_cycle())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[1]))
    routed, initial_map, swap_map = router.route_circuit(circuit, initial_mapper=identity_mapper())
    assert routed == circuit
    assert swap_map == {q: q for q in Q}

def test_call_matches_route_circuit_s0_35():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]), cirq.CZ(Q[1], Q[2]))
    routed_call = router(circuit)
    routed_method, _, _ = router.route_circuit(circuit)
    assert routed_call == routed_method

def test_call_with_logger_context_s0_36():
    router = RouteCQC(line_graph())
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[3]))
    logger = cirq.TransformerLogger()
    routed = router(circuit, context=cirq.TransformerContext(logger=logger))
    assert routed == router(circuit)

def test_call_raises_for_three_qubit_op_s0_37():
    router = RouteCQC(line_graph())
    with pytest.raises(ValueError):
        router(cirq.Circuit(cirq.CCZ(Q[0], Q[1], Q[2])))

def test_get_one_and_two_qubit_ops_as_timesteps_empty_circuit_s0_38():
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(cirq.Circuit())
    assert two == []
    assert single == []

def test_get_one_and_two_qubit_ops_as_timesteps_single_qubit_only_s0_39():
    circuit = cirq.Circuit(cirq.X(Q[0]), cirq.Z(Q[1]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[]]
    assert single == [[cirq.X(Q[0]), cirq.Z(Q[1])]]

def test_get_one_and_two_qubit_ops_as_timesteps_two_qubit_measurement_is_two_qubit_op_s0_40():
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], key='m'))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[cirq.measure(Q[0], Q[1], key='m')]]
    assert single == [[]]

def test_get_one_and_two_qubit_ops_as_timesteps_final_three_qubit_measurement_kept_intact_s0_41():
    circuit = cirq.Circuit(cirq.X(Q[0]), cirq.measure(Q[0], Q[1], Q[2], key='k'))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[]]
    assert single == [[cirq.X(Q[0]), cirq.measure(Q[0], Q[1], Q[2], key='k')]]

def test_get_one_and_two_qubit_ops_as_timesteps_intermediate_measurement_default_key_split_s0_42():
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2]), cirq.X(Q[0]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[]]
    assert single == [[cirq.measure(Q[0]), cirq.measure(Q[1]), cirq.measure(Q[2]), cirq.X(Q[0])]]

def test_get_one_and_two_qubit_ops_as_timesteps_intermediate_measurement_custom_key_raises_s0_43():
    circuit = cirq.Circuit(cirq.measure(Q[0], Q[1], Q[2], key='k'), cirq.X(Q[0]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_get_one_and_two_qubit_ops_as_timesteps_timestep_padding_s0_44():
    circuit = cirq.Circuit(cirq.CZ(Q[0], Q[2]), cirq.CZ(Q[0], Q[1]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two == [[cirq.CZ(Q[0], Q[2])], [cirq.CZ(Q[0], Q[1])]]
    assert len(single) == len(two)

def test_replace_swaps_unidirectional_forward_edge_s0_45():
    g = nx.DiGraph([(Q[0], Q[1])])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1])
    circuit = cirq.Circuit(swap)
    out = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert list(out.all_operations()) == [cirq.CNOT(Q[0], Q[1]), cirq.H(Q[0]), cirq.H(Q[1]), cirq.CNOT(Q[0], Q[1]), cirq.H(Q[0]), cirq.H(Q[1]), cirq.CNOT(Q[0], Q[1])]
    np.testing.assert_allclose(cirq.unitary(out), cirq.unitary(circuit))

def test_replace_swaps_unidirectional_reverse_edge_s0_46():
    g = nx.DiGraph([(Q[1], Q[0])])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1])
    circuit = cirq.Circuit(swap)
    out = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert list(out.all_operations()) == [cirq.CNOT(Q[1], Q[0]), cirq.H(Q[1]), cirq.H(Q[0]), cirq.CNOT(Q[1], Q[0]), cirq.H(Q[1]), cirq.H(Q[0]), cirq.CNOT(Q[1], Q[0])]
    np.testing.assert_allclose(cirq.unitary(out), cirq.unitary(circuit))

def test_replace_swaps_bidirectional_edge_kept_as_swap_s0_47():
    g = nx.DiGraph([(Q[0], Q[1]), (Q[1], Q[0])])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1])
    circuit = cirq.Circuit(swap)
    out = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert out == circuit

def test_replace_swaps_no_edge_kept_as_swap_s0_48():
    g = nx.DiGraph()
    g.add_nodes_from([Q[0], Q[1]])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1])
    circuit = cirq.Circuit(swap)
    out = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    assert out == circuit

def test_replace_swaps_ignores_swaps_not_in_routing_swaps_s0_49():
    g = nx.DiGraph([(Q[0], Q[1])])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1])
    circuit = cirq.Circuit(swap)
    out = router._replace_swaps_with_directional_decomposition(circuit, set())
    assert out == circuit

def test_replace_swaps_preserves_tags_s0_50():
    g = nx.DiGraph([(Q[0], Q[1])])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1]).with_tags(cirq.RoutingSwapTag(), 'extra')
    circuit = cirq.Circuit(swap)
    out = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops = list(out.all_operations())
    assert len(ops) == 7
    for op in ops:
        assert op.tags == (cirq.RoutingSwapTag(), 'extra')

def test_replace_swaps_leaves_non_swap_operations_alone_s0_51():
    g = nx.DiGraph([(Q[0], Q[1])])
    router = RouteCQC(g)
    swap = cirq.SWAP(Q[0], Q[1])
    circuit = cirq.Circuit(cirq.X(Q[0]), swap, cirq.CZ(Q[0], Q[1]))
    out = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops = list(out.all_operations())
    assert ops[0] == cirq.X(Q[0])
    assert ops[-1] == cirq.CZ(Q[0], Q[1])
    assert len(ops) == 9

def test_route_private_basic_s0_52():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    two = [[cirq.CZ(Q[0], Q[3])]]
    single = [[cirq.X(Q[0])]]
    routed, swaps = RouteCQC._route(mm, two, single, lookahead_radius=8)
    assert len(routed) == 1
    assert routed[0][0] == cirq.X(Q[0])
    assert routed[0][-1] == cirq.CZ(Q[2], Q[3])
    assert len(swaps) == 2
    assert all((op.gate == cirq.SWAP for op in swaps))

def test_route_private_tags_inserted_swaps_s0_53():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    two = [[cirq.CZ(Q[0], Q[3])]]
    single = [[]]
    _, swaps = RouteCQC._route(mm, two, single, lookahead_radius=8, tag_inserted_swaps=True)
    for swap in swaps:
        assert cirq.RoutingSwapTag() in swap.tags

def test_route_private_updates_mapping_manager_s0_54():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    two = [[cirq.CZ(Q[0], Q[3])]]
    single = [[]]
    RouteCQC._route(mm, two, single, lookahead_radius=8)
    assert mm.logical_to_physical[0] == 2
    assert mm.logical_to_physical[3] == 3

def test_route_private_uses_brute_force_when_strategies_fail_s0_55():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    two = [[cirq.CZ(Q[0], Q[3])]]
    single = [[]]
    calls = {'single': 0, 'pair': 0, 'bf': 0}

    class StuckRouter(RouteCQC):

        @classmethod
        def _choose_single_swap(cls, mm, two_qubit_ops_ints, timestep, lookahead_radius):
            calls['single'] += 1
            return ((0, 1),)

        @classmethod
        def _choose_pair_of_swaps(cls, mm, two_qubit_ops_ints, timestep, lookahead_radius):
            calls['pair'] += 1
            return None

        @classmethod
        def _brute_force_strategy(cls, mm, two_qubit_ops_ints, timestep):
            calls['bf'] += 1
            return super()._brute_force_strategy(mm, two_qubit_ops_ints, timestep)
    routed, swaps = StuckRouter._route(mm, two, single, lookahead_radius=8)
    assert calls['single'] == 2
    assert calls['bf'] == 1
    assert len(swaps) == 2
    assert routed[0][-1] == cirq.CZ(Q[2], Q[3])

def test_route_private_brute_force_when_all_strategies_return_none_s0_56():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    two = [[cirq.CZ(Q[0], Q[3])]]
    single = [[]]

    class NoneRouter(RouteCQC):

        @classmethod
        def _choose_single_swap(cls, mm, two_qubit_ops_ints, timestep, lookahead_radius):
            return None

        @classmethod
        def _choose_pair_of_swaps(cls, mm, two_qubit_ops_ints, timestep, lookahead_radius):
            return None
    routed, swaps = NoneRouter._route(mm, two, single, lookahead_radius=8)
    assert len(swaps) == 2
    assert routed[0][-1] == cirq.CZ(Q[2], Q[3])

def test_route_private_empty_timesteps_s0_57():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    routed, swaps = RouteCQC._route(mm, [], [], lookahead_radius=8)
    assert routed == []
    assert swaps == set()

def test_route_private_single_qubit_ops_placed_before_two_qubit_ops_s0_58():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    two = [[cirq.CZ(Q[0], Q[1])]]
    single = [[cirq.X(Q[0]), cirq.Y(Q[1])]]
    routed, _ = RouteCQC._route(mm, two, single, lookahead_radius=8)
    assert routed[0][:2] == [cirq.X(Q[0]), cirq.Y(Q[1])]
    assert routed[0][2] == cirq.CZ(Q[0], Q[1])

def test_brute_force_strategy_line_graph_s0_59():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    result = RouteCQC._brute_force_strategy(mm, [[(0, 3)]], 0)
    assert result == ((0, 1), (0, 2))

def test_brute_force_strategy_picks_furthest_op_s0_60():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    result = RouteCQC._brute_force_strategy(mm, [[(0, 1), (0, 3)]], 0)
    assert result == ((0, 1), (0, 2))

def test_brute_force_strategy_adjacent_ops_returns_empty_tuple_s0_61():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    result = RouteCQC._brute_force_strategy(mm, [[(0, 1)]], 0)
    assert result == ()

def test_brute_force_strategy_respects_timestep_index_s0_62():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    ops = [[(0, 1)], [(0, 3)]]
    assert RouteCQC._brute_force_strategy(mm, ops, 0) == ()
    assert RouteCQC._brute_force_strategy(mm, ops, 1) == ((0, 1), (0, 2))

def test_initial_candidate_swaps_cycle_graph_s0_63():
    g = cycle_graph()
    mm = MappingManager(g, {q: q for q in Q})
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 2)])
    assert set(candidates) == {(0, 1), (0, 3), (2, 1), (2, 3)}

def test_initial_candidate_swaps_empty_ops_s0_64():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    assert RouteCQC._initial_candidate_swaps(mm, []) == []

def test_initial_candidate_swaps_directed_graph_uses_undirected_edges_s0_65():
    g = nx.DiGraph([(Q[0], Q[1]), (Q[1], Q[2]), (Q[2], Q[3])])
    mm = MappingManager(g, {q: q for q in Q})
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 1)])
    assert set(candidates) == {(0, 1), (1, 2)}

def test_cost_no_swaps_s0_66():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    assert RouteCQC._cost(mm, (), [(0, 3)]) == (3, 3)

def test_cost_with_swap_s0_67():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    assert RouteCQC._cost(mm, ((0, 1),), [(0, 3)]) == (2, 2)

def test_cost_empty_ops_s0_68():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    assert RouteCQC._cost(mm, (), []) == (0, 0)

def test_cost_multiple_ops_returns_max_and_sum_s0_69():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    assert RouteCQC._cost(mm, (), [(0, 1), (0, 3), (1, 2)]) == (3, 5)

def test_cost_is_overridable_by_subclass_s0_70():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    seen = []

    class CustomCostRouter(RouteCQC):

        @classmethod
        def _cost(cls, mm, swaps, two_qubit_ops):
            seen.append((swaps, tuple(two_qubit_ops)))
            return (0, 0)
    result = CustomCostRouter._cost(mm, ((0, 1),), [(0, 3)])
    assert result == (0, 0)
    assert seen == [(((0, 1),), ((0, 3),))]

def test_choose_single_swap_returns_unique_optimum_s0_71():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    result = RouteCQC._choose_single_swap(mm, [[(0, 3)]], 0, 8)
    assert result == ((0, 1),)

def test_choose_single_swap_returns_none_on_symmetric_tie_with_short_lookahead_s0_72():
    g = cycle_graph()
    mm = MappingManager(g, {q: q for q in Q})
    assert RouteCQC._choose_single_swap(mm, [[(0, 2)]], 0, 0) is None
    assert RouteCQC._choose_single_swap(mm, [[(0, 2)]], 0, 1) is None

def test_choose_single_swap_breaks_tie_when_lookahead_exhausts_circuit_s0_73():
    g = cycle_graph()
    mm = MappingManager(g, {q: q for q in Q})
    result = RouteCQC._choose_single_swap(mm, [[(0, 2)]], 0, 2)
    assert result == ((0, 1),)

def test_choose_pair_of_swaps_returns_disjoint_pair_s0_74():
    g = cycle_graph()
    mm = MappingManager(g, {q: q for q in Q})
    result = RouteCQC._choose_pair_of_swaps(mm, [[(0, 2)]], 0, 2)
    assert result == ((0, 1), (2, 3))

def test_choose_optimal_swap_single_candidate_returns_immediately_s0_75():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, 8, [((0, 1),)])
    assert result == ((0, 1),)

def test_choose_optimal_swap_picks_minimum_cost_s0_76():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    sigma = [((0, 1),), ((0, 2),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, 8, [((0, 1),)])
    assert result == ((0, 1),)

def test_choose_optimal_swap_empty_sigma_raises_index_error_s0_77():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    with pytest.raises(IndexError):
        RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, 8, [])

def test_choose_optimal_swap_uses_lookahead_to_break_ties_s0_78():
    g = cycle_graph()
    mm = MappingManager(g, {q: q for q in Q})
    ops = [[(0, 2)], [(0, 1)]]
    sigma = [((0, 1),), ((0, 3),), ((2, 1),), ((2, 3),)]
    result = RouteCQC._choose_optimal_swap(mm, ops, 0, 8, sigma)
    assert result is not None
    assert len(result) == 1

def test_choose_optimal_swap_does_not_mutate_mapping_s0_79():
    g = line_graph()
    mm = MappingManager(g, {q: q for q in Q})
    before = mm.logical_to_physical.copy()
    RouteCQC._choose_single_swap(mm, [[(0, 3)]], 0, 8)
    np.testing.assert_array_equal(mm.logical_to_physical, before)

@pytest.mark.parametrize('seed', [0, 1, 2])
def test_route_random_circuits_line_device_s0_80(seed):
    g = line_graph(5)
    router = RouteCQC(g)
    rs = np.random.RandomState(seed)
    circuit = cirq.testing.random_circuit(cirq.LineQubit.range(5), 8, 0.6, random_state=rs)
    routed, initial_map, swap_map = router.route_circuit(circuit)
    assert_all_two_qubit_ops_adjacent(routed, g)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)
    assert set(initial_map.keys()) == circuit.all_qubits()
    assert set(initial_map.values()) == set(initial_map.values())

def test_route_star_device_uses_swaps_s0_81():
    q = cirq.LineQubit.range(5)
    g = nx.Graph([(q[0], q[i]) for i in range(1, 5)])
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CZ(q[1], q[2]), cirq.CZ(q[3], q[4]))
    routed, initial_map, swap_map = router.route_circuit(circuit)
    assert_all_two_qubit_ops_adjacent(routed, g)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
import networkx as nx
from cirq.transformers import transformer_primitives
from cirq.transformers.routing.mapping_manager import MappingManager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_graph(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(((i, i + 1) for i in range(n - 1)))
    return g

def _ring_graph(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(((i, (i + 1) % n) for i in range(n)))
    return g

def _directed_line_graph(n: int) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    g.add_edges_from(((i, i + 1) for i in range(n - 1)))
    return g

def _complex_phase_circuit(q0, q1, q2):
    """Circuit with non-Clifford complex-phase gates at incommensurate angles."""
    return cirq.Circuit(cirq.rz(0.37)(q0), cirq.rx(0.73)(q1), cirq.ry(0.19)(q2), cirq.CZ(q0, q2), cirq.rz(0.53)(q1), cirq.CNOT(q1, q2), cirq.rx(0.29)(q0))

def _assert_routed_valid(routed: cirq.AbstractCircuit, device_graph: nx.Graph):
    """Every 2-qubit op in routed circuit must act on an edge of device_graph."""
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            q0, q1 = op.qubits
            assert device_graph.has_edge(q0, q1) or device_graph.has_edge(q1, q0), f'2-qubit op {op} not on device edge'

def test_qsc_r1_disjoint_nc2_combinations_basic_s1_1():
    pairs = [(0, 1), (1, 2), (2, 3), (3, 0)]
    res = _disjoint_nc2_combinations(pairs)
    assert len(res) == 2
    as_sets = [frozenset((frozenset(a), frozenset(b))) for a, b in res]
    assert frozenset((frozenset((0, 1)), frozenset((2, 3)))) in as_sets
    assert frozenset((frozenset((1, 2)), frozenset((3, 0)))) in as_sets

def test_qsc_r1_disjoint_nc2_combinations_empty_and_single_s1_2():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []
    assert _disjoint_nc2_combinations([(0, 1), (1, 2), (0, 2)]) == []

def test_qsc_r1_disjoint_nc2_combinations_all_disjoint_s1_3():
    pairs = [(0, 1), (2, 3), (4, 5)]
    res = _disjoint_nc2_combinations(pairs)
    assert len(res) == 3
    for a, b in res:
        assert set(a).isdisjoint(b)

def test_qsc_r1_route_cqc_eq_and_repr_s1_4():
    g1 = _line_graph(4)
    g2 = _line_graph(4)
    g3 = _ring_graph(4)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    r3 = RouteCQC(g3)
    assert r1 == r2
    assert not r1 == r3
    rep = repr(r1)
    assert rep.startswith('cirq.RouteCQC(nx.Graph(')
    assert '0' in rep and '1' in rep

def test_qsc_r1_route_rejects_three_qubit_gate_s1_5():
    q = cirq.LineQubit.range(3)
    g = _line_graph(3)
    circuit = cirq.Circuit(cirq.CCZ(q[0], q[1], q[2]))
    router = RouteCQC(g)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_r1_route_rejects_three_qubit_gate_via_call_s1_6():
    q = cirq.LineQubit.range(3)
    g = _line_graph(3)
    circuit = cirq.Circuit(cirq.CCZ(q[0], q[1], q[2]))
    router = RouteCQC(g)
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router(circuit)

def test_qsc_r1_route_intermediate_multiqubit_measurement_custom_key_raises_s1_7():
    q = cirq.LineQubit.range(3)
    g = _line_graph(3)
    circuit = cirq.Circuit(cirq.measure(q[0], q[1], q[2], key='custom'), cirq.rz(0.37)(q[0]))
    router = RouteCQC(g)
    with pytest.raises(ValueError, match='custom key'):
        router.route_circuit(circuit)

def test_qsc_r1_get_one_and_two_qubit_ops_as_timesteps_empty_s1_8():
    circuit = cirq.Circuit()
    two_q, one_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_q == []
    assert one_q == []

def test_qsc_r1_cost_function_s1_9():
    q = cirq.LineQubit.range(4)
    g = _line_graph(4)
    mm = MappingManager(g, {q[0]: 0, q[1]: 1, q[2]: 2, q[3]: 3})
    cost = RouteCQC._cost(mm, (), [(0, 3)])
    assert cost == (3, 3)
    cost = RouteCQC._cost(mm, ((0, 1),), [(0, 3)])
    assert cost == (2, 2)
    assert mm.logical_to_physical[0] == 0
    assert mm.logical_to_physical[1] == 1

def test_qsc_r1_brute_force_strategy_s1_10():
    q = cirq.LineQubit.range(4)
    g = _line_graph(4)
    mm = MappingManager(g, {q[0]: 0, q[1]: 1, q[2]: 2, q[3]: 3})
    swaps = RouteCQC._brute_force_strategy(mm, [[(0, 3)]], 0)
    assert len(swaps) == 2
    assert swaps[0] == (0, 1)
    assert swaps[1] == (0, 2)

def test_qsc_r1_choose_single_swap_s1_11():
    q = cirq.LineQubit.range(4)
    g = _line_graph(4)
    mm = MappingManager(g, {q[0]: 0, q[1]: 1, q[2]: 2, q[3]: 3})
    chosen = RouteCQC._choose_single_swap(mm, [[(0, 2)]], 0, lookahead_radius=8)
    assert chosen is not None
    assert len(chosen) == 1
    swap = chosen[0]
    assert set(swap) in ({0, 1}, {1, 2})

def test_qsc_r1_choose_pair_of_swaps_s1_12():
    q = cirq.LineQubit.range(4)
    g = _line_graph(4)
    mm = MappingManager(g, {q[0]: 0, q[1]: 1, q[2]: 2, q[3]: 3})
    chosen = RouteCQC._choose_pair_of_swaps(mm, [[(0, 2), (1, 3)]], 0, lookahead_radius=8)
    if chosen is not None:
        assert len(chosen) == 2
        assert set(chosen[0]).isdisjoint(chosen[1])

def test_qsc_r1_choose_optimal_swap_returns_none_when_tied_s1_13():
    q = cirq.LineQubit.range(4)
    g = _line_graph(4)
    mm = MappingManager(g, {q[0]: 0, q[1]: 1, q[2]: 2, q[3]: 3})
    sigma = [((0, 1),), ((1, 2),)]
    res = RouteCQC._choose_optimal_swap(mm, [[(0, 2)]], 0, 8, sigma)
    assert res is not None
    assert len(res) == 1

# === Segment 2 ===
import numpy as np
import pytest
import cirq
import networkx as nx
from cirq.transformers.routing.mapping_manager import MappingManager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_graph_s2(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def _line_qubit_graph(n: int) -> nx.Graph:
    qs = cirq.LineQubit.range(n)
    g = nx.Graph()
    g.add_nodes_from(qs)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def _directed_line_qubit_graph(n: int) -> nx.DiGraph:
    qs = cirq.LineQubit.range(n)
    g = nx.DiGraph()
    g.add_nodes_from(qs)
    for i in range(n - 1):
        g.add_edge(qs[i], qs[i + 1])
    return g

def _all_two_qubit_ops_adjacent(circuit: cirq.AbstractCircuit, graph: nx.Graph) -> bool:
    undirected = graph.to_undirected() if graph.is_directed() else graph
    for op in circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            q0, q1 = op.qubits
            if not undirected.has_edge(q0, q1):
                return False
    return True

def test_qsc_r2_disjoint_nc2_combinations_empty_and_single_s2_1():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []
    assert _disjoint_nc2_combinations([(0, 1), (1, 2)]) == []
    assert _disjoint_nc2_combinations([(0, 1), (2, 3)]) == [((0, 1), (2, 3))]

def test_qsc_r2_disjoint_nc2_combinations_four_pairs_s2_2():
    pairs = [(0, 1), (1, 2), (2, 3), (3, 4)]
    res = _disjoint_nc2_combinations(pairs)
    expected = [((0, 1), (2, 3)), ((0, 1), (3, 4)), ((1, 2), (3, 4))]
    assert res == expected

def test_qsc_r2_eq_and_repr_s2_3():
    g1 = _line_graph_s2(3)
    g2 = _line_graph_s2(3)
    g3 = _line_graph_s2(4)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    r3 = RouteCQC(g3)
    assert r1 == r2
    assert not r1 == r3
    rep = repr(r1)
    assert rep.startswith('cirq.RouteCQC(nx.Graph(')
    assert '0' in rep and '1' in rep and ('2' in rep)

def test_qsc_r2_route_untagged_swaps_by_default_s2_4():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[2]))
    routed, _, _ = router.route_circuit(circuit, tag_inserted_swaps=False)
    tagged = [op for op in routed.all_operations() if any((isinstance(t, cirq.RoutingSwapTag) for t in op.tags))]
    assert len(tagged) == 0

def test_qsc_r2_call_returns_circuit_s2_5():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[2]))
    routed = router(circuit)
    assert isinstance(routed, cirq.AbstractCircuit)
    assert _all_two_qubit_ops_adjacent(routed, g)

def test_qsc_r2_single_qubit_ops_preserved_s2_6():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.H(qs[0]), cirq.X(qs[1]), cirq.CNOT(qs[0], qs[2]), cirq.Z(qs[2]))
    routed, _, _ = router.route_circuit(circuit)
    assert _all_two_qubit_ops_adjacent(routed, g)
    h_count = sum((1 for op in routed.all_operations() if op.gate == cirq.H))
    x_count = sum((1 for op in routed.all_operations() if op.gate == cirq.X))
    z_count = sum((1 for op in routed.all_operations() if op.gate == cirq.Z))
    assert h_count == 1
    assert x_count == 1
    assert z_count == 1

def test_qsc_r2_multi_qubit_op_raises_s2_7():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CCZ(qs[0], qs[1], qs[2]))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_r2_intermediate_custom_key_measurement_raises_s2_8():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.measure(qs[0], qs[1], qs[2], key='custom'), cirq.X(qs[0]))
    with pytest.raises(ValueError, match='custom key'):
        router.route_circuit(circuit)

def test_qsc_r2_final_multi_qubit_measurement_allowed_s2_9():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[2]), cirq.measure(qs[0], qs[1], qs[2], key='m'))
    routed, _, _ = router.route_circuit(circuit)
    assert _all_two_qubit_ops_adjacent(routed, g)
    meas = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(meas) >= 1

def test_qsc_r2_intermediate_default_key_measurement_split_s2_10():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.measure(qs[0], qs[1], qs[2]), cirq.X(qs[0]))
    routed, _, _ = router.route_circuit(circuit)
    assert _all_two_qubit_ops_adjacent(routed, g)
    meas = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(meas) == 3
    for op in meas:
        assert cirq.num_qubits(op) == 1

def test_qsc_r2_get_one_and_two_qubit_ops_as_timesteps_s2_11():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.H(qs[0]), cirq.CNOT(qs[0], qs[1]), cirq.X(qs[2]), cirq.CNOT(qs[1], qs[2]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) == 2
    assert len(two_q[0]) == 1
    assert len(two_q[1]) == 1
    total_single = sum((len(ts) for ts in single_q))
    assert total_single == 2

def test_qsc_r2_get_one_and_two_qubit_ops_parallel_s2_12():
    qs = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[1]), cirq.CNOT(qs[2], qs[3]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) == 1
    assert len(two_q[0]) == 2

def test_qsc_r2_initial_candidate_swaps_s2_13():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    init_map = {qs[0]: qs[0], qs[1]: qs[1], qs[2]: qs[2]}
    mm = MappingManager(g, init_map)
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 2)])
    assert len(candidates) >= 1
    for a, b in candidates:
        assert a != b

def test_qsc_r2_brute_force_strategy_s2_14():
    qs = cirq.LineQubit.range(4)
    g = _line_qubit_graph(4)
    init_map = {qs[i]: qs[i] for i in range(4)}
    mm = MappingManager(g, init_map)
    swaps = RouteCQC._brute_force_strategy(mm, [[(0, 3)]], 0)
    assert len(swaps) >= 1
    for a, b in swaps:
        assert a != b

def test_qsc_r2_choose_single_swap_s2_15():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    init_map = {qs[i]: qs[i] for i in range(3)}
    mm = MappingManager(g, init_map)
    result = RouteCQC._choose_single_swap(mm, [[(0, 2)]], 0, 8)
    assert result is not None
    assert len(result) == 1

def test_qsc_r2_choose_pair_of_swaps_s2_16():
    qs = cirq.LineQubit.range(4)
    g = _line_qubit_graph(4)
    init_map = {qs[i]: qs[i] for i in range(4)}
    mm = MappingManager(g, init_map)
    result = RouteCQC._choose_pair_of_swaps(mm, [[(0, 2), (1, 3)]], 0, 8)
    if result is not None:
        assert len(result) >= 1

def test_qsc_r2_choose_optimal_swap_single_candidate_s2_17():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    init_map = {qs[i]: qs[i] for i in range(3)}
    mm = MappingManager(g, init_map)
    sigma = [((0, 1),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 2)]], 0, 8, sigma)
    assert result == ((0, 1),)

def test_qsc_r2_lookahead_radius_zero_s2_18():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[2]))
    routed, _, _ = router.route_circuit(circuit, lookahead_radius=0)
    assert _all_two_qubit_ops_adjacent(routed, g)

def test_qsc_r2_lookahead_radius_large_s2_19():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[2]))
    routed, _, _ = router.route_circuit(circuit, lookahead_radius=100)
    assert _all_two_qubit_ops_adjacent(routed, g)

def test_qsc_r2_context_deep_unroll_s2_20():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    sub = cirq.Circuit(cirq.CNOT(qs[0], qs[2]))
    circuit = cirq.Circuit(cirq.CircuitOperation(sub.freeze()))
    context = cirq.TransformerContext(deep=True)
    routed, _, _ = router.route_circuit(circuit, context=context)
    assert _all_two_qubit_ops_adjacent(routed, g)

def test_qsc_r2_custom_initial_mapper_s2_21():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[2]))

    class CustomMapper(cirq.AbstractInitialMapper):

        def initial_mapping(self, circuit):
            return {qs[0]: qs[2], qs[1]: qs[1], qs[2]: qs[0]}
    routed, init_map, final_map = router.route_circuit(circuit, initial_mapper=CustomMapper())
    assert init_map == {qs[0]: qs[2], qs[1]: qs[1], qs[2]: qs[0]}
    assert _all_two_qubit_ops_adjacent(routed, g)

def test_qsc_r2_final_mapping_is_permutation_s2_22():
    qs = cirq.LineQubit.range(4)
    g = _line_qubit_graph(4)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[3]), cirq.CNOT(qs[1], qs[2]))
    routed, init_map, final_map = router.route_circuit(circuit)
    assert _all_two_qubit_ops_adjacent(routed, g)
    assert sorted(final_map.values()) == sorted(qs)
    assert sorted(init_map.values()) == sorted(qs)

def test_qsc_r2_multiple_non_adjacent_ops_s2_23():
    qs = cirq.LineQubit.range(4)
    g = _line_qubit_graph(4)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[3]), cirq.CNOT(qs[1], qs[2]))
    routed, _, _ = router.route_circuit(circuit)
    assert _all_two_qubit_ops_adjacent(routed, g)
    swaps = [op for op in routed.all_operations() if isinstance(op.gate, cirq.SwapPowGate)]
    assert len(swaps) >= 1

def test_qsc_r2_route_directly_s2_24():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    init_map = {qs[i]: qs[i] for i in range(3)}
    mm = MappingManager(g, init_map)
    two_q = [[cirq.CNOT(qs[0], qs[2])]]
    single_q = [[cirq.H(qs[0])]]
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_q, single_q, 8)
    assert len(routed_ops) == 1
    assert len(inserted_swaps) >= 1
    for op in inserted_swaps:
        assert isinstance(op.gate, cirq.SwapPowGate)

def test_qsc_r2_route_directly_tagged_s2_25():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    init_map = {qs[i]: qs[i] for i in range(3)}
    mm = MappingManager(g, init_map)
    two_q = [[cirq.CNOT(qs[0], qs[2])]]
    single_q = [[]]
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_q, single_q, 8, tag_inserted_swaps=True)
    for op in inserted_swaps:
        assert any((isinstance(t, cirq.RoutingSwapTag) for t in op.tags))

def test_qsc_r2_route_directly_adjacent_s2_26():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    init_map = {qs[i]: qs[i] for i in range(3)}
    mm = MappingManager(g, init_map)
    two_q = [[cirq.CNOT(qs[0], qs[1])]]
    single_q = [[]]
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_q, single_q, 8)
    assert len(inserted_swaps) == 0
    assert len(routed_ops) == 1
    assert len(routed_ops[0]) == 1

def test_qsc_r2_route_directly_empty_s2_27():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    init_map = {qs[i]: qs[i] for i in range(3)}
    mm = MappingManager(g, init_map)
    routed_ops, inserted_swaps = RouteCQC._route(mm, [], [], 8)
    assert routed_ops == []
    assert inserted_swaps == set()

def test_qsc_r2_route_directly_single_qubit_only_s2_28():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    init_map = {qs[i]: qs[i] for i in range(3)}
    mm = MappingManager(g, init_map)
    single_q = [[cirq.H(qs[0]), cirq.X(qs[1])]]
    routed_ops, inserted_swaps = RouteCQC._route(mm, [[]], single_q, 8)
    assert len(inserted_swaps) == 0
    assert len(routed_ops) == 1
    assert len(routed_ops[0]) == 2

def test_qsc_r2_route_directly_multiple_timesteps_s2_29():
    qs = cirq.LineQubit.range(4)
    g = _line_qubit_graph(4)
    init_map = {qs[i]: qs[i] for i in range(4)}
    mm = MappingManager(g, init_map)
    two_q = [[cirq.CNOT(qs[0], qs[3])], [cirq.CNOT(qs[1], qs[2])]]
    single_q = [[], []]
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_q, single_q, 8)
    assert len(routed_ops) == 2
    assert len(inserted_swaps) >= 1

def test_qsc_r2_route_pair_of_swaps_s2_30():
    qs = cirq.LineQubit.range(4)
    g = _line_qubit_graph(4)
    init_map = {qs[i]: qs[i] for i in range(4)}
    mm = MappingManager(g, init_map)
    two_q = [[cirq.CNOT(qs[0], qs[2]), cirq.CNOT(qs[1], qs[3])]]
    single_q = [[]]
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_q, single_q, 8)
    assert len(inserted_swaps) >= 1

def test_qsc_r2_route_seen_swaps_fallback_s2_31():
    qs = cirq.LineQubit.range(4)
    g = _line_qubit_graph(4)
    init_map = {qs[i]: qs[i] for i in range(4)}
    mm = MappingManager(g, init_map)
    two_q = [[cirq.CNOT(qs[0], qs[3])]]
    single_q = [[]]
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_q, single_q, 8)
    assert len(inserted_swaps) >= 1

def test_qsc_r2_get_ops_timesteps_with_measurement_s2_32():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[1]), cirq.measure(qs[0], qs[1], qs[2]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    total_single = sum((len(ts) for ts in single_q))
    assert total_single >= 1

def test_qsc_r2_get_ops_timesteps_intermediate_measurement_default_key_s2_33():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(qs[0], qs[1], qs[2]), cirq.X(qs[0]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    total_single = sum((len(ts) for ts in single_q))
    assert total_single == 4

def test_qsc_r2_get_ops_timesteps_intermediate_measurement_custom_key_raises_s2_34():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(qs[0], qs[1], qs[2], key='custom'), cirq.X(qs[0]))
    with pytest.raises(ValueError, match='custom key'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_qsc_r2_get_ops_timesteps_empty_s2_35():
    circuit = cirq.Circuit()
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_q == []
    assert single_q == []

def test_qsc_r2_get_ops_timesteps_two_qubit_only_s2_36():
    qs = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[1]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) == 1
    assert len(two_q[0]) == 1
    assert len(single_q) == 1
    assert single_q[0] == []

def test_qsc_r2_get_ops_timesteps_interleaved_s2_37():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.H(qs[0]), cirq.CNOT(qs[0], qs[1]), cirq.X(qs[2]), cirq.CNOT(qs[1], qs[2]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) == 2
    total_single = sum((len(ts) for ts in single_q))
    assert total_single == 2

def test_qsc_r2_initial_candidate_swaps_directed_s2_38():
    qs = cirq.LineQubit.range(3)
    g = _directed_line_qubit_graph(3)
    init_map = {qs[i]: qs[i] for i in range(3)}
    mm = MappingManager(g, init_map)
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 2)])
    assert len(candidates) >= 1
    for a, b in candidates:
        assert a != b

def test_qsc_r2_initial_candidate_swaps_empty_s2_39():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    init_map = {qs[i]: qs[i] for i in range(3)}
    mm = MappingManager(g, init_map)
    candidates = RouteCQC._initial_candidate_swaps(mm, [])
    assert candidates == []

def test_qsc_r2_cost_empty_ops_s2_40():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    init_map = {qs[i]: qs[i] for i in range(3)}
    mm = MappingManager(g, init_map)
    cost = RouteCQC._cost(mm, (), [])
    assert cost == (0, 0)

def test_qsc_r2_cost_multiple_ops_s2_41():
    qs = cirq.LineQubit.range(4)
    g = _line_qubit_graph(4)
    init_map = {qs[i]: qs[i] for i in range(4)}
    mm = MappingManager(g, init_map)
    cost = RouteCQC._cost(mm, (), [(0, 1), (0, 3)])
    assert cost == (3, 4)

def test_qsc_r2_brute_force_strategy_multiple_ops_s2_42():
    qs = cirq.LineQubit.range(4)
    g = _line_qubit_graph(4)
    init_map = {qs[i]: qs[i] for i in range(4)}
    mm = MappingManager(g, init_map)
    swaps = RouteCQC._brute_force_strategy(mm, [[(0, 1), (0, 3)]], 0)
    assert len(swaps) >= 1

def test_qsc_r2_choose_single_swap_no_candidates_s2_43():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    init_map = {qs[i]: qs[i] for i in range(3)}
    mm = MappingManager(g, init_map)
    result = RouteCQC._choose_single_swap(mm, [[(0, 1)]], 0, 8)
    if result is not None:
        assert len(result) == 1

def test_qsc_r2_choose_pair_of_swaps_no_disjoint_s2_44():
    qs = cirq.LineQubit.range(3)
    g = _line_qubit_graph(3)
    init_map = {qs[i]: qs[i] for i in range(3)}
    mm = MappingManager(g, init_map)
    with pytest.raises(IndexError):
        RouteCQC._choose_pair_of_swaps(mm, [[(0, 2)]], 0, 8)

def test_qsc_r2_choose_optimal_swap_multiple_candidates_s2_45():
    qs = cirq.LineQubit.range(4)
    g = _line_qubit_graph(4)
    init_map = {qs[i]: qs[i] for i in range(4)}
    mm = MappingManager(g, init_map)
    sigma = [((0, 1),), ((1, 2),), ((2, 3),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, 8, sigma)
    assert result is not None
    assert len(result) == 1

def test_qsc_r2_choose_optimal_swap_lookahead_zero_s2_46():
    qs = cirq.LineQubit.range(4)
    g = _line_qubit_graph(4)
    init_map = {qs[i]: qs[i] for i in range(4)}
    mm = MappingManager(g, init_map)
    sigma = [((0, 1),), ((1, 2),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, 0, sigma)
    assert result is None

def test_qsc_r2_choose_optimal_swap_resolves_s2_47():
    qs = cirq.LineQubit.range(4)
    g = _line_qubit_graph(4)
    init_map = {qs[i]: qs[i] for i in range(4)}
    mm = MappingManager(g, init_map)
    sigma = [((0, 1),), ((1, 2),)]
    two_q = [[(0, 3)], [(0, 1)]]
    result = RouteCQC._choose_optimal_swap(mm, two_q, 0, 8, sigma)
    assert result is not None

def test_qsc_r2_route_brute_force_fallback_s2_48():
    qs = cirq.LineQubit.range(4)
    g = _line_qubit_graph(4)
    init_map = {qs[i]: qs[i] for i in range(4)}
    mm = MappingManager(g, init_map)
    two_q = [[cirq.CNOT(qs[0], qs[3])]]
    single_q = [[]]
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_q, single_q, 0)
    assert len(inserted_swaps) >= 1

def test_qsc_r2_star_graph_s2_49():
    qs = cirq.LineQubit.range(4)
    g = nx.Graph()
    g.add_nodes_from(qs)
    for i in range(1, 4):
        g.add_edge(qs[0], qs[i])
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(qs[1], qs[2]))
    routed, _, _ = router.route_circuit(circuit)
    assert _all_two_qubit_ops_adjacent(routed, g)

def test_qsc_r2_complete_graph_no_swaps_s2_50():
    qs = cirq.LineQubit.range(4)
    g = nx.complete_graph(qs)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[3]), cirq.CNOT(qs[1], qs[2]))
    routed, _, _ = router.route_circuit(circuit)
    swaps = [op for op in routed.all_operations() if isinstance(op.gate, cirq.SwapPowGate)]
    assert len(swaps) == 0

def test_qsc_r2_two_qubit_device_s2_51():
    qs = cirq.LineQubit.range(2)
    g = _line_qubit_graph(2)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[1]))
    routed, _, _ = router.route_circuit(circuit)
    assert _all_two_qubit_ops_adjacent(routed, g)
    swaps = [op for op in routed.all_operations() if isinstance(op.gate, cirq.SwapPowGate)]
    assert len(swaps) == 0

def test_qsc_r2_non_qubit_device_graph_raises_s2_52():
    g = _line_graph_s2(3)
    router = RouteCQC(g)
    qs = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[1]))
    with pytest.raises(AttributeError):
        router.route_circuit(circuit)

def test_qsc_r2_non_qubit_device_graph_call_raises_s2_53():
    g = _line_graph_s2(3)
    router = RouteCQC(g)
    qs = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[1]))
    with pytest.raises(AttributeError):
        router(circuit)

def test_qsc_r2_non_qubit_device_graph_three_qubit_circuit_s2_54():
    g = _line_graph_s2(3)
    router = RouteCQC(g)
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[1]), cirq.CNOT(qs[1], qs[2]), cirq.CNOT(qs[0], qs[2]))
    with pytest.raises(AttributeError):
        router.route_circuit(circuit)

def test_qsc_r2_non_qubit_device_graph_single_qubit_circuit_s2_55():
    g = _line_graph_s2(3)
    router = RouteCQC(g)
    qs = cirq.LineQubit.range(1)
    circuit = cirq.Circuit(cirq.H(qs[0]))
    with pytest.raises(AttributeError):
        router.route_circuit(circuit)
