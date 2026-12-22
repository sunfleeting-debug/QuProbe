from __future__ import annotations

# === Segment 0 ===
"""Comprehensive deterministic pytest suite for
``cirq.transformers.routing.route_circuit_cqc``.

All symbols are imported from the real installed package.
"""
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing import mapping_manager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations
LINE_QUBITS = cirq.LineQubit.range(4)

def line_graph(n: int=4) -> nx.Graph:
    qs = cirq.LineQubit.range(n)
    g = nx.Graph()
    g.add_edges_from(((qs[i], qs[i + 1]) for i in range(n - 1)))
    return g

def directed_line_graph(n: int=4) -> nx.DiGraph:
    qs = cirq.LineQubit.range(n)
    g = nx.DiGraph()
    g.add_edges_from(((qs[i], qs[i + 1]) for i in range(n - 1)))
    return g

class _IdentityMapper(cirq.AbstractInitialMapper):
    """Deterministic initial mapper that maps every logical qubit to itself."""

    def __init__(self, qubits):
        self._qubits = list(qubits)

    def initial_mapping(self, circuit):
        return {q: q for q in self._qubits}

def make_mapping_manager(graph: nx.Graph, n: int=4) -> mapping_manager.MappingManager:
    qs = cirq.LineQubit.range(n)
    return mapping_manager.MappingManager(graph, {q: q for q in qs})

def test_disjoint_nc2_combinations_documented_example_s0_1():
    q = list(range(5))
    result = _disjoint_nc2_combinations([(q[0], q[1]), (q[2], q[3]), (q[1], q[4])])
    assert result == [((q[0], q[1]), (q[2], q[3])), ((q[2], q[3]), (q[1], q[4]))]

def test_disjoint_nc2_combinations_empty_s0_2():
    assert _disjoint_nc2_combinations([]) == []

def test_disjoint_nc2_combinations_single_pair_s0_3():
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_disjoint_nc2_combinations_all_overlapping_s0_4():
    assert _disjoint_nc2_combinations([(0, 1), (1, 2)]) == []

def test_disjoint_nc2_combinations_some_disjoint_s0_5():
    result = _disjoint_nc2_combinations([(0, 1), (1, 2), (3, 4)])
    assert result == [((0, 1), (3, 4)), ((1, 2), (3, 4))]

def test_disjoint_nc2_combinations_return_types_s0_6():
    result = _disjoint_nc2_combinations([(0, 1), (2, 3)])
    assert isinstance(result, list)
    assert all((isinstance(p, tuple) and len(p) == 2 for p in result))
    assert result == [((0, 1), (2, 3))]

def test_disjoint_nc2_combinations_preserves_order_of_combinations_s0_7():
    result = _disjoint_nc2_combinations([(0, 1), (2, 3), (4, 5)])
    assert result == [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5))]

def test_init_stores_device_graph_s0_8():
    g = line_graph(4)
    router = RouteCQC(g)
    assert router.device_graph is g

def test_eq_equal_graphs_different_objects_s0_9():
    a = RouteCQC(line_graph(4))
    b = RouteCQC(line_graph(4))
    assert a == b
    assert not a != b

def test_eq_different_topology_s0_10():
    a = RouteCQC(line_graph(4))
    b = RouteCQC(nx.Graph([(LINE_QUBITS[0], LINE_QUBITS[1])]))
    assert a != b

def test_eq_undirected_vs_directed_is_false_s0_11():
    a = RouteCQC(line_graph(3))
    b = RouteCQC(directed_line_graph(3))
    assert a != b

def test_eq_with_non_routecqc_raises_attribute_error_s0_12():
    router = RouteCQC(line_graph(3))
    with pytest.raises(AttributeError):
        _ = router == 5

def test_repr_contains_class_name_and_adjacency_s0_13():
    router = RouteCQC(line_graph(3))
    text = repr(router)
    assert text.startswith('cirq.RouteCQC(nx.Graph(')
    assert 'LineQubit(0)' in text

def test_route_circuit_returns_triple_of_expected_types_s0_14():
    router = RouteCQC(line_graph(4))
    circuit = cirq.Circuit(cirq.CNOT(LINE_QUBITS[0], LINE_QUBITS[3]))
    result = router.route_circuit(circuit)
    assert isinstance(result, tuple) and len(result) == 3
    routed, initial_map, swap_map = result
    assert isinstance(routed, cirq.AbstractCircuit)
    assert isinstance(initial_map, dict)
    assert isinstance(swap_map, dict)
    for k, v in initial_map.items():
        assert isinstance(k, cirq.Qid) and isinstance(v, cirq.Qid)

def test_route_circuit_makes_all_two_qubit_ops_adjacent_s0_15():
    qs = cirq.LineQubit.range(5)
    device = line_graph(5)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[4]), cirq.CNOT(qs[1], qs[3]), cirq.CNOT(qs[2], qs[0]))
    router = RouteCQC(device)
    routed, _, _ = router.route_circuit(circuit)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device.has_edge(a, b)

def test_route_circuit_preserves_unitary_up_to_permutation_s0_16():
    qs = cirq.LineQubit.range(4)
    device = line_graph(4)
    circuit = cirq.Circuit(cirq.H(qs[0]), cirq.CNOT(qs[0], qs[3]), cirq.CNOT(qs[3], qs[1]), cirq.X(qs[2]))
    router = RouteCQC(device)
    routed, initial_map, swap_map = router.route_circuit(circuit)
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

def test_route_circuit_does_not_mutate_input_s0_17():
    qs = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[3]))
    before = circuit.copy()
    RouteCQC(line_graph(4)).route_circuit(circuit)
    assert circuit == before

def test_route_circuit_already_adjacent_needs_no_swaps_with_identity_mapper_s0_18():
    qs = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[1]), cirq.CNOT(qs[2], qs[3]))
    routed, initial_map, _ = RouteCQC(line_graph(4)).route_circuit(circuit, initial_mapper=_IdentityMapper(qs))
    assert initial_map == {q: q for q in qs}
    assert list(routed.all_operations()) == list(circuit.all_operations())

def test_tag_inserted_swaps_adds_routing_swap_tag_s0_19():
    qs = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[3]))
    routed, _, _ = RouteCQC(line_graph(4)).route_circuit(circuit, initial_mapper=_IdentityMapper(qs), tag_inserted_swaps=True)
    tags = [t for op in routed.all_operations() for t in op.tags]
    assert any((isinstance(t, cirq.RoutingSwapTag) for t in tags))

def test_no_tag_when_tag_inserted_swaps_false_s0_20():
    qs = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[3]))
    routed, _, _ = RouteCQC(line_graph(4)).route_circuit(circuit, initial_mapper=_IdentityMapper(qs), tag_inserted_swaps=False)
    tags = [t for op in routed.all_operations() for t in op.tags]
    assert not any((isinstance(t, cirq.RoutingSwapTag) for t in tags))

@pytest.mark.parametrize('radius', [0, 1, 8, 100])
def test_lookahead_radius_values_still_route_s0_21(radius):
    qs = cirq.LineQubit.range(5)
    device = line_graph(5)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[4]), cirq.CNOT(qs[1], qs[3]))
    routed, _, _ = RouteCQC(device).route_circuit(circuit, lookahead_radius=radius)
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            assert device.has_edge(*op.qubits)

def test_three_qubit_gate_raises_value_error_s0_22():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CCX(qs[0], qs[1], qs[2]))
    with pytest.raises(ValueError, match='only have ops that act on 1 or 2 qubits'):
        RouteCQC(line_graph(4)).route_circuit(circuit)

def test_three_qubit_measurement_is_allowed_s0_23():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(qs[0], qs[1], qs[2], key='m'))
    routed, _, _ = RouteCQC(line_graph(4)).route_circuit(circuit)
    assert isinstance(routed, cirq.AbstractCircuit)

def test_intermediate_three_qubit_measurement_custom_key_raises_s0_24():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(qs[0], qs[1], qs[2], key='custom'), cirq.X(qs[0]))
    with pytest.raises(ValueError, match='custom key are not supported'):
        RouteCQC(line_graph(4)).route_circuit(circuit)

def test_intermediate_three_qubit_measurement_default_key_is_split_s0_25():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.measure(qs[0], qs[1], qs[2]), cirq.X(qs[0]))
    routed, _, _ = RouteCQC(line_graph(4)).route_circuit(circuit)
    measures = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measures) == 3
    assert all((cirq.num_qubits(op) == 1 for op in measures))

def test_final_three_qubit_measurement_is_kept_intact_s0_26():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(qs[0]), cirq.measure(qs[0], qs[1], qs[2], key='m'))
    routed, _, _ = RouteCQC(line_graph(4)).route_circuit(circuit)
    measures = [op for op in routed.all_operations() if cirq.is_measurement(op)]
    assert len(measures) == 1
    assert cirq.num_qubits(measures[0]) == 3

def test_call_returns_equivalent_circuit_s0_27():
    qs = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[3]))
    router = RouteCQC(line_graph(4))
    called = router(circuit, initial_mapper=_IdentityMapper(qs))
    routed, _, _ = router.route_circuit(circuit, initial_mapper=_IdentityMapper(qs))
    assert called == routed

def test_call_propagates_value_error_s0_28():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CCX(qs[0], qs[1], qs[2]))
    with pytest.raises(ValueError):
        RouteCQC(line_graph(4))(circuit)

def test_call_accepts_tag_inserted_swaps_s0_29():
    qs = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[3]))
    called = RouteCQC(line_graph(4))(circuit, initial_mapper=_IdentityMapper(qs), tag_inserted_swaps=True)
    assert any((isinstance(t, cirq.RoutingSwapTag) for op in called.all_operations() for t in op.tags))

def test_get_one_and_two_qubit_ops_as_timesteps_basic_s0_30():
    qs = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.X(qs[0]), cirq.CNOT(qs[0], qs[1]), cirq.CNOT(qs[2], qs[3]), cirq.Y(qs[1]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert isinstance(two_qubit_ops, list) and isinstance(single_qubit_ops, list)
    assert len(two_qubit_ops) == len(single_qubit_ops)
    first_two = two_qubit_ops[0]
    assert len(first_two) == 2
    assert all((cirq.num_qubits(op) == 2 for op in first_two))
    single_ops = [op for ts in single_qubit_ops for op in ts]
    assert sorted((str(op) for op in single_ops)) == sorted(['X(q(0))', 'Y(q(1))'])

def test_get_one_and_two_qubit_ops_as_timesteps_intermediate_measure_default_key_s0_31():
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[1]), cirq.measure(qs[0], qs[1], qs[2]), cirq.X(qs[0]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    single_ops = [op for ts in single_qubit_ops for op in ts]
    measure_ops = [op for op in single_ops if cirq.is_measurement(op)]
    assert len(measure_ops) == 3
    assert all((cirq.num_qubits(op) == 1 for op in measure_ops))

def test_replace_swaps_unidirectional_uses_hadamard_decomposition_s0_32():
    qs = cirq.LineQubit.range(3)
    router = RouteCQC(directed_line_graph(3))
    swap = cirq.SWAP(qs[0], qs[1])
    circuit = cirq.Circuit(swap)
    out = router._replace_swaps_with_directional_decomposition(circuit, {swap})
    ops_out = list(out.all_operations())
    assert len(ops_out) == 7
    assert ops_out[0] == cirq.CNOT(qs[0], qs[1])
    assert ops_out[1] == cirq.H(qs[0])
    assert ops_out[2] == cirq.H(qs[1])
    assert ops_out[3] == cirq.CNOT(qs[0], qs[1])
    cirq.testing.assert_allclose_up_to_global_phase(cirq.Circuit(out.all_operations()).unitary(), circuit.unitary(), atol=1e-06)

def test_replace_swaps_reverse_only_edge_uses_correct_control_s0_33():
    qs = cirq.LineQubit.range(3)
    dg = nx.DiGraph()
    dg.add_edge(qs[1], qs[0])
    router = RouteCQC(dg)
    swap = cirq.SWAP(qs[0], qs[1])
    out = router._replace_swaps_with_directional_decomposition(cirq.Circuit(swap), {swap})
    ops_out = list(out.all_operations())
    assert len(ops_out) == 7
    assert ops_out[0] == cirq.CNOT(qs[1], qs[0])
    assert ops_out[3] == cirq.CNOT(qs[1], qs[0])
    assert ops_out[6] == cirq.CNOT(qs[1], qs[0])

def test_replace_swaps_bidirectional_keeps_swap_s0_34():
    qs = cirq.LineQubit.range(3)
    dg = nx.DiGraph()
    dg.add_edges_from([(qs[0], qs[1]), (qs[1], qs[0])])
    router = RouteCQC(dg)
    swap = cirq.SWAP(qs[0], qs[1])
    out = router._replace_swaps_with_directional_decomposition(cirq.Circuit(swap), {swap})
    assert list(out.all_operations()) == [swap]

def test_replace_swaps_op_not_in_routing_set_untouched_s0_35():
    qs = cirq.LineQubit.range(3)
    router = RouteCQC(directed_line_graph(3))
    swap = cirq.SWAP(qs[0], qs[1])
    out = router._replace_swaps_with_directional_decomposition(cirq.Circuit(swap), set())
    assert list(out.all_operations()) == [swap]

def test_replace_swaps_preserves_tags_on_decomposed_ops_s0_36():
    qs = cirq.LineQubit.range(3)
    router = RouteCQC(directed_line_graph(3))
    tagged_swap = cirq.SWAP(qs[0], qs[1]).with_tags(cirq.RoutingSwapTag())
    out = router._replace_swaps_with_directional_decomposition(cirq.Circuit(tagged_swap), {tagged_swap})
    assert all((cirq.RoutingSwapTag() in op.tags for op in out.all_operations()))

def test_directed_device_routing_produces_direction_respecting_cnots_s0_37():
    qs = cirq.LineQubit.range(4)
    dg = directed_line_graph(4)
    ug = dg.to_undirected()
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[3]))
    routed, _, _ = RouteCQC(dg).route_circuit(circuit, initial_mapper=cirq.LineInitialMapper(ug))
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            assert dg.has_edge(*op.qubits)

def test_initial_candidate_swaps_returns_incident_edges_s0_38():
    mm = make_mapping_manager(line_graph(4), 4)
    cands = RouteCQC._initial_candidate_swaps(mm, [(0, 3)])
    assert isinstance(cands, list)
    assert all((len(p) == 2 for p in cands))
    assert (int(0), int(1)) in [(int(a), int(b)) for a, b in cands] or (int(1), int(0)) in [(int(a), int(b)) for a, b in cands]

def test_initial_candidate_swaps_directed_uses_undirected_edges_s0_39():
    qs = cirq.LineQubit.range(3)
    dg = nx.DiGraph()
    dg.add_edges_from([(qs[0], qs[1]), (qs[1], qs[2])])
    mm = mapping_manager.MappingManager(dg, {q: q for q in qs})
    cands = {(int(a), int(b)) for a, b in RouteCQC._initial_candidate_swaps(mm, [(0, 2)])}
    assert cands == {(0, 1), (2, 1)}

def test_cost_is_symmetric_and_does_not_change_mapping_s0_40():
    mm = make_mapping_manager(line_graph(4), 4)
    before = list(mm.logical_to_physical)
    result = RouteCQC._cost(mm, ((0, 1),), [(0, 3)])
    assert result == (2, 2)
    assert list(mm.logical_to_physical) == before

def test_cost_empty_swaps_reports_plain_distance_s0_41():
    mm = make_mapping_manager(line_graph(4), 4)
    assert RouteCQC._cost(mm, (), [(0, 1)]) == (1, 1)
    assert RouteCQC._cost(mm, (), [(0, 3)]) == (3, 3)

def test_choose_single_swap_returns_tuple_of_pairs_s0_42():
    mm = make_mapping_manager(line_graph(4), 4)
    chosen = RouteCQC._choose_single_swap(mm, [[(0, 3)]], 0, 8)
    assert isinstance(chosen, tuple)
    assert len(chosen) >= 1
    assert all((len(p) == 2 for p in chosen))

def test_choose_pair_of_swaps_returns_tuple_s0_43():
    mm = make_mapping_manager(line_graph(4), 4)
    chosen = RouteCQC._choose_pair_of_swaps(mm, [[(0, 3)]], 0, 8)
    assert isinstance(chosen, tuple)
    assert all((len(p) == 2 for p in chosen))

def test_choose_optimal_swap_returns_none_when_ambiguous_s0_44():
    mm = make_mapping_manager(line_graph(4), 4)
    sigma = [((0, 1),), ((2, 3),)]
    assert RouteCQC._choose_optimal_swap(mm, [[], [], []], 0, 1, sigma) is None

def test_choose_optimal_swap_returns_first_when_unresolvable_but_no_lookahead_s0_45():
    mm = make_mapping_manager(line_graph(4), 4)
    sigma = [((0, 1),), ((2, 3),)]
    assert RouteCQC._choose_optimal_swap(mm, [[], [], []], 0, 8, sigma) == ((0, 1),)

def test_brute_force_strategy_returns_shortest_path_swaps_s0_46():
    mm = make_mapping_manager(line_graph(4), 4)
    swaps = RouteCQC._brute_force_strategy(mm, [[(0, 3)]], 0)
    assert swaps == ((0, 1), (0, 2))

def test_brute_force_strategy_adjacent_yields_empty_s0_47():
    mm = make_mapping_manager(line_graph(4), 4)
    swaps = RouteCQC._brute_force_strategy(mm, [[(0, 1)]], 0)
    assert swaps == ()

def test_route_returns_routed_ops_and_inserted_swaps_s0_48():
    qs = cirq.LineQubit.range(4)
    mm = make_mapping_manager(line_graph(4), 4)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[3]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, lookahead_radius=8)
    assert isinstance(routed_ops, list)
    assert all((isinstance(ts, list) for ts in routed_ops))
    assert isinstance(inserted_swaps, set)
    assert inserted_swaps
    assert all((isinstance(op, cirq.Operation) for op in inserted_swaps))

def test_deep_context_unrolls_circuit_operation_s0_49():
    qs = cirq.LineQubit.range(4)
    device = line_graph(4)
    sub = cirq.FrozenCircuit(cirq.CNOT(qs[0], qs[1]), cirq.CNOT(qs[1], qs[2]))
    tagged_op = cirq.CircuitOperation(sub).with_tags('<mapped_circuit_op>')
    circuit = cirq.Circuit(tagged_op)
    routed, _, _ = RouteCQC(device).route_circuit(circuit, context=cirq.TransformerContext(deep=True), initial_mapper=cirq.LineInitialMapper(device))
    assert not any((cirq.num_qubits(op) > 2 and (not cirq.is_measurement(op)) for op in routed.all_operations()))

def test_three_qubit_circuit_operation_without_deep_raises_s0_50():
    qs = cirq.LineQubit.range(4)
    sub = cirq.FrozenCircuit(cirq.CNOT(qs[0], qs[1]), cirq.CNOT(qs[1], qs[2]))
    tagged_op = cirq.CircuitOperation(sub).with_tags('<mapped_circuit_op>')
    circuit = cirq.Circuit(tagged_op)
    with pytest.raises(ValueError):
        RouteCQC(line_graph(4)).route_circuit(circuit)

def test_disjoint_nc2_combinations_duplicate_pairs_s0_51():
    assert _disjoint_nc2_combinations([(0, 1), (0, 1)]) == []

def test_route_is_deterministic_on_fixed_random_circuit_s0_52():
    qs = cirq.LineQubit.range(5)
    device = line_graph(5)
    circuit = cirq.testing.random_circuit(qubits=qs, n_moments=8, op_density=0.6, random_state=1234)
    router = RouteCQC(device)
    first, _, _ = router.route_circuit(circuit)
    second, _, _ = router.route_circuit(circuit)
    assert first == second

def test_route_fixed_random_circuit_satisfies_all_invariants_s0_53():
    qs = cirq.LineQubit.range(5)
    device = line_graph(5)
    circuit = cirq.testing.random_circuit(qubits=qs, n_moments=8, op_density=0.6, random_state=99)
    routed, initial_map, swap_map = RouteCQC(device).route_circuit(circuit)
    assert all((device.has_edge(*op.qubits) for op in routed.all_operations() if cirq.num_qubits(op) == 2))
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

def test_directed_routing_preserves_unitary_up_to_permutation_s0_54():
    qs = cirq.LineQubit.range(4)
    dg = directed_line_graph(4)
    ug = dg.to_undirected()
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[3]))
    routed, initial_map, swap_map = RouteCQC(dg).route_circuit(circuit, initial_mapper=cirq.LineInitialMapper(ug))
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)

def test_initial_mapper_result_is_returned_verbatim_s0_55():
    qs = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[1]))
    mapper = _IdentityMapper(qs)
    _, initial_map, _ = RouteCQC(line_graph(4)).route_circuit(circuit, initial_mapper=mapper)
    assert initial_map == mapper.initial_mapping(circuit)

def test_route_with_tag_inserted_swaps_tags_returned_swaps_s0_56():
    qs = cirq.LineQubit.range(4)
    device = line_graph(4)
    mm = make_mapping_manager(device, 4)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[3]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    _, inserted_swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, lookahead_radius=8, tag_inserted_swaps=True)
    assert inserted_swaps
    assert all((cirq.RoutingSwapTag() in op.tags for op in inserted_swaps))

def test_ne_operator_is_reflection_of_eq_s0_57():
    a = RouteCQC(line_graph(3))
    b = RouteCQC(line_graph(3))
    c = RouteCQC(line_graph(4))
    assert a == b and (not a != b)
    assert a != c and (not a == c)

def test_grid_device_routing_invariants_s0_58():
    q = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1), cirq.GridQubit(1, 0), cirq.GridQubit(1, 1)]
    device = nx.Graph([(q[0], q[1]), (q[0], q[2]), (q[1], q[3]), (q[2], q[3])])
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]), cirq.CNOT(q[1], q[2]))
    router = RouteCQC(device)
    routed, initial_map, swap_map = router.route_circuit(circuit)
    assert all((device.has_edge(*op.qubits) for op in routed.all_operations() if cirq.num_qubits(op) == 2))
    cirq.testing.assert_circuits_have_same_unitary_given_final_permutation(routed, circuit.transform_qubits(initial_map), swap_map)
    assert routed == router.route_circuit(circuit)[0]

def test_route_untagged_inserted_swaps_s0_59():
    qs = cirq.LineQubit.range(4)
    mm = make_mapping_manager(line_graph(4), 4)
    circuit = cirq.Circuit(cirq.CNOT(qs[0], qs[3]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    _, inserted_swaps = RouteCQC._route(mm, two_qubit_ops, single_qubit_ops, lookahead_radius=8, tag_inserted_swaps=False)
    assert inserted_swaps
    assert all((not op.tags for op in inserted_swaps))

# === Segment 1 ===
import itertools
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing import mapping_manager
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

def _assert_routed_circuit_equivalent(original: cirq.AbstractCircuit, routed: cirq.AbstractCircuit, initial_mapping: dict[cirq.Qid, cirq.Qid], final_mapping: dict[cirq.Qid, cirq.Qid], device_graph: nx.Graph) -> None:
    """Verify the routed circuit is executable and semantically equivalent.

    The routing algorithm inserts SWAPs and relabels qubits.  The net effect
    must be a permutation of the original circuit's unitary (up to the
    initial/final mapping).  We verify:
      1. Every 2-qubit op in the routed circuit acts on an edge of the device.
      2. The routed circuit's unitary, when conjugated by the final->initial
         permutation, matches the original circuit's unitary.
    """
    for op in routed.all_operations():
        if cirq.num_qubits(op) == 2:
            q0, q1 = op.qubits
            assert device_graph.has_edge(q0, q1) or device_graph.has_edge(q1, q0), f'2-qubit op {op} not on device edge'
    logical_qubits = sorted(original.all_qubits(), key=str)
    if not logical_qubits:
        return
    final_to_logical = {v: k for k, v in final_mapping.items()}
    relabeled = routed.transform_qubits(lambda q: final_to_logical.get(q, q))
    all_q = sorted(set(original.all_qubits()) | set(relabeled.all_qubits()), key=str)
    if len(all_q) > 6:
        return
    u_orig = cirq.unitary(cirq.Circuit(original.all_operations()), qubit_order=all_q)
    u_routed = cirq.unitary(cirq.Circuit(relabeled.all_operations()), qubit_order=all_q)
    d = u_orig.shape[0]
    overlap = abs(np.trace(u_orig.conj().T @ u_routed)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_disjoint_nc2_combinations_basic_s1_1():
    pairs = [(0, 1), (1, 2), (2, 3), (0, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3))]

def test_qsc_r1_disjoint_nc2_combinations_all_disjoint_s1_2():
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    expected = [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5))]
    assert result == expected

def test_qsc_r1_disjoint_nc2_combinations_none_disjoint_s1_3():
    pairs = [(0, 1), (1, 2), (2, 0)]
    assert _disjoint_nc2_combinations(pairs) == []

def test_qsc_r1_disjoint_nc2_combinations_empty_and_single_s1_4():
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_qsc_r1_disjoint_nc2_combinations_shared_endpoint_s1_5():
    assert _disjoint_nc2_combinations([(0, 1), (1, 0)]) == []
    assert _disjoint_nc2_combinations([(0, 1), (1, 2)]) == []

def test_qsc_r1_route_cqc_init_and_eq_s1_6():
    g1 = _line_graph(4)
    g2 = _line_graph(4)
    g3 = _ring_graph(4)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    r3 = RouteCQC(g3)
    assert r1 == r2
    assert not r1 == r3
    assert r1.device_graph is g1

def test_qsc_r1_route_cqc_repr_s1_7():
    g = _line_graph(3)
    r = RouteCQC(g)
    rep = repr(r)
    assert rep.startswith('cirq.RouteCQC(nx.Graph(')
    assert '0' in rep and '1' in rep and ('2' in rep)

def test_qsc_r1_get_one_and_two_qubit_ops_timesteps_parallel_two_qubit_s1_8():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.Moment([cirq.CNOT(q0, q1), cirq.CNOT(q2, q3)]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two) == 1
    assert len(two[0]) == 2
    assert single == [[]]

def test_qsc_r1_get_one_and_two_qubit_ops_timesteps_measurement_intermediate_default_key_s1_9():
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(q0, q1, q2)]), cirq.Moment([cirq.CNOT(q0, q1)]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(single[0]) == 3
    assert all((cirq.num_qubits(op) == 1 for op in single[0]))
    assert all((isinstance(op.gate, cirq.MeasurementGate) for op in single[0]))

def test_qsc_r1_get_one_and_two_qubit_ops_timesteps_measurement_intermediate_custom_key_raises_s1_10():
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([cirq.measure(q0, q1, q2, key='custom')]), cirq.Moment([cirq.CNOT(q0, q1)]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)

def test_qsc_r1_route_circuit_rejects_three_qubit_gate_s1_11():
    q0, q1, q2 = cirq.LineQubit.range(3)
    g = _line_graph(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.CCZ(q0, q1, q2))
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_r1_directional_decomposition_preserves_swap_unitary_s1_12():
    q0, q1 = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_nodes_from([0, 1])
    g.add_edge(0, 1)
    router = RouteCQC(g)
    swap_op = cirq.SWAP(q0, q1)
    decomposed = router._replace_swaps_with_directional_decomposition(cirq.Circuit(swap_op), {swap_op})
    u_decomp = cirq.unitary(decomposed)
    u_swap = cirq.unitary(cirq.Circuit(swap_op))
    d = u_swap.shape[0]
    overlap = abs(np.trace(u_swap.conj().T @ u_decomp)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_directional_decomposition_reverse_edge_s1_13():
    q0, q1 = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_nodes_from([0, 1])
    g.add_edge(1, 0)
    router = RouteCQC(g)
    swap_op = cirq.SWAP(q0, q1)
    decomposed = router._replace_swaps_with_directional_decomposition(cirq.Circuit(swap_op), {swap_op})
    u_decomp = cirq.unitary(decomposed)
    u_swap = cirq.unitary(cirq.Circuit(swap_op))
    d = u_swap.shape[0]
    overlap = abs(np.trace(u_swap.conj().T @ u_decomp)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_initial_candidate_swaps_line_s1_14():
    q0, q1, q2 = cirq.LineQubit.range(3)
    g = _line_graph(3)
    mm = mapping_manager.MappingManager(g, {q0: 0, q1: 1, q2: 2})
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 1)])
    assert (0, 1) in candidates or (1, 0) in candidates

def test_qsc_r1_initial_candidate_swaps_ring_s1_15():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    g = _ring_graph(4)
    mm = mapping_manager.MappingManager(g, {q0: 0, q1: 1, q2: 2, q3: 3})
    candidates = RouteCQC._initial_candidate_swaps(mm, [(0, 1)])
    assert (0, 1) in candidates or (1, 0) in candidates

def test_qsc_r1_cost_no_swaps_s1_16():
    q0, q1, q2 = cirq.LineQubit.range(3)
    g = _line_graph(3)
    mm = mapping_manager.MappingManager(g, {q0: 0, q1: 1, q2: 2})
    cost = RouteCQC._cost(mm, (), [(0, 2)])
    assert cost == (2, 2)

def test_qsc_r1_cost_with_swap_reduces_distance_s1_17():
    q0, q1, q2 = cirq.LineQubit.range(3)
    g = _line_graph(3)
    mm = mapping_manager.MappingManager(g, {q0: 0, q1: 1, q2: 2})
    cost = RouteCQC._cost(mm, ((0, 1),), [(0, 2)])
    assert cost == (1, 1)
    assert mm.logical_to_physical[0] == 0
    assert mm.logical_to_physical[1] == 1

def test_qsc_r1_cost_multiple_ops_s1_18():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    g = _line_graph(4)
    mm = mapping_manager.MappingManager(g, {q0: 0, q1: 1, q2: 2, q3: 3})
    cost = RouteCQC._cost(mm, (), [(0, 1), (0, 3)])
    assert cost == (3, 4)

def test_qsc_r1_choose_optimal_swap_single_candidate_s1_19():
    q0, q1, q2 = cirq.LineQubit.range(3)
    g = _line_graph(3)
    mm = mapping_manager.MappingManager(g, {q0: 0, q1: 1, q2: 2})
    sigma = [((0, 1),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 2)]], 0, 8, sigma)
    assert result == ((0, 1),)

def test_qsc_r1_choose_optimal_swap_picks_min_cost_s1_20():
    q0, q1, q2 = cirq.LineQubit.range(3)
    g = _line_graph(3)
    mm = mapping_manager.MappingManager(g, {q0: 0, q1: 1, q2: 2})
    sigma = [((0, 1),), ((1, 2),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 2)]], 0, 8, sigma)
    assert result in [((0, 1),), ((1, 2),)]

def test_qsc_r1_choose_optimal_swap_returns_none_on_tie_with_lookahead_s1_21():
    q0, q1, q2 = cirq.LineQubit.range(3)
    g = _line_graph(3)
    mm = mapping_manager.MappingManager(g, {q0: 0, q1: 1, q2: 2})
    sigma = [((0, 1),), ((1, 2),)]
    two_ops = [[(0, 2)], [(0, 2)]]
    result = RouteCQC._choose_optimal_swap(mm, two_ops, 0, 1, sigma)
    assert result is None

def test_qsc_r1_choose_single_swap_s1_22():
    q0, q1, q2 = cirq.LineQubit.range(3)
    g = _line_graph(3)
    mm = mapping_manager.MappingManager(g, {q0: 0, q1: 1, q2: 2})
    result = RouteCQC._choose_single_swap(mm, [[(0, 2)]], 0, 8)
    assert result is not None
    assert len(result) == 1

def test_qsc_r1_choose_pair_of_swaps_s1_23():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    g = _line_graph(4)
    mm = mapping_manager.MappingManager(g, {q0: 0, q1: 1, q2: 2, q3: 3})
    result = RouteCQC._choose_pair_of_swaps(mm, [[(0, 1), (2, 3)]], 0, 8)
    if result is not None:
        assert len(result) == 2

def test_qsc_r1_brute_force_strategy_line_s1_24():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    g = _line_graph(4)
    mm = mapping_manager.MappingManager(g, {q0: 0, q1: 1, q2: 2, q3: 3})
    result = RouteCQC._brute_force_strategy(mm, [[(0, 3)]], 0)
    assert result == ((0, 1), (0, 2))

def test_qsc_r1_brute_force_strategy_adjacent_s1_25():
    q0, q1 = cirq.LineQubit.range(2)
    g = _line_graph(2)
    mm = mapping_manager.MappingManager(g, {q0: 0, q1: 1})
    result = RouteCQC._brute_force_strategy(mm, [[(0, 1)]], 0)
    assert result == ()

def test_qsc_r1_route_circuit_intermediate_custom_key_measurement_raises_s1_26():
    q0, q1, q2 = cirq.LineQubit.range(3)
    g = _line_graph(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit(cirq.measure(q0, q1, q2, key='custom'), cirq.CNOT(q0, q2))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        router.route_circuit(circuit)

def test_qsc_r1_route_direct_no_timesteps_s1_27():
    q0, q1 = cirq.LineQubit.range(2)
    g = _line_graph(2)
    mm = mapping_manager.MappingManager(g, {q0: 0, q1: 1})
    routed_ops, swaps = RouteCQC._route(mm, [], [], 8)
    assert routed_ops == []
    assert swaps == set()

# === Segment 2 ===
import networkx as nx
import numpy as np
import pytest
import cirq
from cirq.transformers.routing import mapping_manager
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_graph_s2(n: int) -> nx.Graph:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def test_qsc_r2_disjoint_nc2_combinations_exact_s2_1():
    pairs = [(0, 1), (1, 2), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3))]
    assert _disjoint_nc2_combinations([]) == []
    assert _disjoint_nc2_combinations([(0, 1)]) == []
    pairs2 = [(0, 1), (2, 3), (4, 5)]
    result2 = _disjoint_nc2_combinations(pairs2)
    assert len(result2) == 3
    assert ((0, 1), (2, 3)) in result2
    assert ((0, 1), (4, 5)) in result2
    assert ((2, 3), (4, 5)) in result2

def test_qsc_r2_route_circuit_rejects_three_qubit_op_s2_2():
    device = _line_graph_s2(3)
    router = RouteCQC(device)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.Moment([cirq.CCZ(q[0], q[1], q[2])])])
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router.route_circuit(circuit)

def test_qsc_r2_route_circuit_intermediate_custom_key_measurement_raises_s2_3():
    device = _line_graph_s2(3)
    router = RouteCQC(device)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.Moment([cirq.measure(q[0], q[1], q[2], key='custom')]), cirq.Moment([cirq.X(q[0])])])
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        router.route_circuit(circuit)

def test_qsc_r2_eq_and_repr_s2_4():
    g1 = _line_graph_s2(3)
    g2 = _line_graph_s2(3)
    g3 = _line_graph_s2(4)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    r3 = RouteCQC(g3)
    assert r1 == r2
    assert r1 != r3
    assert 'RouteCQC' in repr(r1)
