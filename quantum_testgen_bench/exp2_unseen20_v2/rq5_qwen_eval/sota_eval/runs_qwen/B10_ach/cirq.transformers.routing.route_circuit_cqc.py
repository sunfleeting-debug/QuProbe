# === Segment 0 ===
import networkx as nx
import cirq
import pytest
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_qubit_graph(n):
    """Create a line graph with n LineQubit nodes: q(0)-q(1)-...-q(n-1)."""
    g = nx.Graph()
    qubits = cirq.LineQubit.range(n)
    for i in range(n - 1):
        g.add_edge(qubits[i], qubits[i + 1])
    return g

def _complete_qubit_graph(n):
    """Create a complete graph with n LineQubit nodes."""
    g = nx.Graph()
    qubits = cirq.LineQubit.range(n)
    g.add_nodes_from(qubits)
    for i in range(n):
        for j in range(i + 1, n):
            g.add_edge(qubits[i], qubits[j])
    return g

def _star_qubit_graph(n):
    """Create a star graph with center q(0) and n-1 leaves."""
    g = nx.Graph()
    qubits = cirq.LineQubit.range(n)
    for i in range(1, n):
        g.add_edge(qubits[0], qubits[i])
    return g

def test_disjoint_nc2_combinations_empty_s0_1_s0_1():
    assert _disjoint_nc2_combinations([]) == []

def test_disjoint_nc2_combinations_single_s0_2_s0_2():
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_disjoint_nc2_combinations_two_disjoint_s0_3_s0_3():
    result = _disjoint_nc2_combinations([(0, 1), (2, 3)])
    assert result == [((0, 1), (2, 3))]

def test_disjoint_nc2_combinations_two_overlapping_s0_4_s0_4():
    result = _disjoint_nc2_combinations([(0, 1), (1, 2)])
    assert result == []

def test_disjoint_nc2_combinations_three_pairs_s0_5_s0_5():
    pairs = [(0, 1), (2, 3), (0, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert ((0, 1), (2, 3)) in result
    assert ((0, 1), (0, 2)) not in result
    assert ((2, 3), (0, 2)) not in result
    assert len(result) == 1

def test_disjoint_nc2_combinations_all_disjoint_s0_6_s0_6():
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3

def test_route_cqc_init_stores_device_graph_s0_7_s0_7():
    g = _line_qubit_graph(4)
    router = RouteCQC(g)
    assert router.device_graph is g

def test_route_cqc_repr_s0_8_s0_8():
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    r = repr(router)
    assert 'RouteCQC' in r
    assert 'nx.Graph' in r

def test_route_cqc_eq_same_graph_s0_9_s0_9():
    g1 = _line_qubit_graph(4)
    g2 = _line_qubit_graph(4)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 == r2

def test_route_cqc_neq_different_graph_s0_10_s0_10():
    g1 = _line_qubit_graph(4)
    g2 = _line_qubit_graph(5)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 != r2

def test_route_cqc_empty_circuit_s0_11_s0_11():
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    circuit = cirq.Circuit()
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_single_qubit_gate_s0_12_s0_12():
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q0), cirq.Y(q1), cirq.Z(q2))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_two_qubit_gate_adjacent_s0_13_s0_13():
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_two_qubit_gate_non_adjacent_s0_14_s0_14():
    g = _line_qubit_graph(4)
    router = RouteCQC(g)
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)
    assert len(result) >= 1

def test_route_cqc_complete_graph_no_swaps_needed_s0_15_s0_15():
    g = _complete_qubit_graph(4)
    router = RouteCQC(g)
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)
    ops_list = list(result.all_operations())
    swap_ops = [op for op in ops_list if isinstance(op.gate, type(cirq.SWAP))]
    assert len(swap_ops) == 0

def test_route_cqc_returns_tuple_from_route_circuit_s0_16_s0_16():
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1))
    routed_circuit, initial_mapping, final_mapping = router.route_circuit(circuit)
    assert isinstance(routed_circuit, cirq.Circuit)
    assert isinstance(initial_mapping, dict)
    assert isinstance(final_mapping, dict)

def test_route_cqc_initial_and_final_mapping_keys_s0_17_s0_17():
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1), cirq.X(q2))
    _, initial_mapping, final_mapping = router.route_circuit(circuit)
    assert q0 in initial_mapping
    assert q1 in initial_mapping
    assert q2 in initial_mapping

def test_route_cqc_no_tag_inserted_swaps_by_default_s0_18_s0_18():
    g = _line_qubit_graph(4)
    router = RouteCQC(g)
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3))
    result = router(circuit, tag_inserted_swaps=False)
    all_ops = list(result.all_operations())
    tagged = [op for op in all_ops if len(op.tags) > 0]
    assert len(tagged) == 0

def test_route_cqc_raises_on_three_qubit_gate_s0_19_s0_19():
    g = _line_qubit_graph(4)
    router = RouteCQC(g)
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CCX(q0, q1, q2))
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router(circuit)

def test_route_cqc_lookahead_radius_zero_s0_20_s0_20():
    g = _line_qubit_graph(4)
    router = RouteCQC(g)
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3))
    result = router(circuit, lookahead_radius=0)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_lookahead_radius_large_s0_21_s0_21():
    g = _line_qubit_graph(4)
    router = RouteCQC(g)
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3))
    result = router(circuit, lookahead_radius=100)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_with_context_none_s0_22_s0_22():
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1))
    result = router(circuit, context=None)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_directed_graph_s0_23_s0_23():
    dg = nx.DiGraph()
    q0, q1, q2 = cirq.LineQubit.range(3)
    dg.add_edge(q0, q1)
    dg.add_edge(q1, q2)
    dg.add_edge(q2, q0)
    router = RouteCQC(dg)
    circuit = cirq.Circuit(cirq.CNOT(q0, q2))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_get_one_and_two_qubit_ops_as_timesteps_empty_s0_24_s0_24():
    circuit = cirq.Circuit()
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_q == []
    assert single_q == []

def test_get_one_and_two_qubit_ops_as_timesteps_two_qubit_s0_25_s0_25():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) >= 1
    assert len(two_q[0]) == 1

def test_get_one_and_two_qubit_ops_as_timesteps_mixed_s0_26_s0_26():
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.Moment([cirq.X(q0), cirq.CNOT(q1, q2)])])
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) >= 1
    assert len(single_q) >= 1

def test_choose_single_swap_returns_none_or_tuple_s0_27_s0_27():
    g = _line_qubit_graph(4)
    qubits = cirq.LineQubit.range(4)
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    circuit = cirq.Circuit(cirq.CNOT(qubits[0], qubits[1]))
    mapper = line_initial_mapper.LineInitialMapper(g)
    initial_mapping = mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    result = RouteCQC._choose_single_swap(mm, [[(0, 1)]], 0, lookahead_radius=8)
    assert result is None or isinstance(result, tuple)

def test_choose_optimal_swap_single_candidate_s0_28_s0_28():
    g = _line_qubit_graph(4)
    qubits = cirq.LineQubit.range(4)
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    circuit = cirq.Circuit(cirq.CNOT(qubits[0], qubits[3]))
    mapper = line_initial_mapper.LineInitialMapper(g)
    initial_mapping = mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, lookahead_radius=8, sigma=[((0, 1),)])
    assert isinstance(result, tuple)

def test_replace_swaps_with_directional_decomposition_no_swaps_s0_29_s0_29():
    dg = nx.DiGraph()
    q0, q1, q2 = cirq.LineQubit.range(3)
    dg.add_edge(q0, q1)
    dg.add_edge(q1, q2)
    router = RouteCQC(dg)
    circuit = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    result = router._replace_swaps_with_directional_decomposition(circuit, set())
    assert isinstance(result, cirq.Circuit)

def test_replace_swaps_with_directional_decomposition_with_swap_s0_30_s0_30():
    dg = nx.DiGraph()
    q0, q1, q2 = cirq.LineQubit.range(3)
    dg.add_edge(q0, q1)
    dg.add_edge(q1, q2)
    router = RouteCQC(dg)
    swap_op = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    assert isinstance(result, cirq.Circuit)
    all_ops = list(result.all_operations())
    swap_ops = [op for op in all_ops if isinstance(op.gate, type(cirq.SWAP))]
    assert len(swap_ops) == 0

def test_route_no_swaps_needed_s0_31_s0_31():
    g = _complete_qubit_graph(4)
    qubits = cirq.LineQubit.range(4)
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    circuit = cirq.Circuit(cirq.CNOT(qubits[0], qubits[3]))
    mapper = line_initial_mapper.LineInitialMapper(g)
    initial_mapping = mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_q, single_q, lookahead_radius=8)
    assert len(inserted_swaps) == 0

def test_route_with_tag_inserted_swaps_s0_32_s0_32():
    g = _line_qubit_graph(4)
    qubits = cirq.LineQubit.range(4)
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    circuit = cirq.Circuit(cirq.CNOT(qubits[0], qubits[3]))
    mapper = line_initial_mapper.LineInitialMapper(g)
    initial_mapping = mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    routed_ops, inserted_swaps = RouteCQC._route(mm, two_q, single_q, lookahead_radius=8, tag_inserted_swaps=True)
    for op in inserted_swaps:
        assert len(op.tags) > 0

def test_route_cqc_star_graph_s0_33_s0_33():
    g = _star_qubit_graph(4)
    router = RouteCQC(g)
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q1, q2))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_multiple_two_qubit_gates_s0_34_s0_34():
    g = _line_qubit_graph(5)
    router = RouteCQC(g)
    q0, q1, q2, q3, q4 = cirq.LineQubit.range(5)
    circuit = cirq.Circuit(cirq.CNOT(q0, q2), cirq.CNOT(q1, q3), cirq.CNOT(q2, q4))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_mixed_single_and_two_qubit_s0_35_s0_35():
    g = _line_qubit_graph(4)
    router = RouteCQC(g)
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.H(q0), cirq.CNOT(q0, q3), cirq.X(q1), cirq.Y(q2), cirq.CNOT(q1, q2))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_measurements_s0_36_s0_36():
    g = _line_qubit_graph(3)
    router = RouteCQC(g)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1), cirq.measure(q0, q1, q2))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_as_transformer_s0_37_s0_37():
    g = _line_qubit_graph(4)
    router = RouteCQC(g)
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3))
    result = router(circuit, lookahead_radius=4)
    assert isinstance(result, cirq.Circuit)
import pytest
import networkx as nx
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def test_disjoint_nc2_combinations_empty_s1_1_s0_38():
    assert _disjoint_nc2_combinations([]) == []

def test_disjoint_nc2_combinations_single_pair_s1_2_s0_39():
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_disjoint_nc2_combinations_all_disjoint_s1_3_s0_40():
    pairs = [(0, 1), (2, 3)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3))]

def test_disjoint_nc2_combinations_overlapping_s1_4_s0_41():
    pairs = [(0, 1), (1, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == []

def test_disjoint_nc2_combinations_mixed_s1_5_s0_42():
    pairs = [(0, 1), (1, 2), (3, 4)]
    result = _disjoint_nc2_combinations(pairs)
    assert ((0, 1), (3, 4)) in result
    assert ((1, 2), (3, 4)) in result
    assert ((0, 1), (1, 2)) not in result

def test_disjoint_nc2_combinations_three_pairs_s1_6_s0_43():
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3

def test_route_cqc_eq_same_graph_s1_7_s0_44():
    g = nx.Graph()
    g.add_edges_from([(0, 1), (1, 2)])
    assert RouteCQC(g) == RouteCQC(g)

def test_route_cqc_eq_different_graph_s1_8_s0_45():
    g1 = nx.Graph()
    g1.add_edges_from([(0, 1), (1, 2)])
    g2 = nx.Graph()
    g2.add_edges_from([(0, 1), (1, 2), (2, 3)])
    assert RouteCQC(g1) != RouteCQC(g2)

def test_route_cqc_repr_s1_9_s0_46():
    g = nx.Graph()
    g.add_edge(0, 1)
    r = repr(RouteCQC(g))
    assert 'RouteCQC' in r
    assert 'nx.Graph' in r

def test_route_cqc_raises_on_three_qubit_gate_s1_10_s0_47():
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.TOFFOLI(q0, q1, q2))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        RouteCQC(g)(circuit)

def test_route_cqc_raises_on_three_qubit_gate_ccz_s1_11_s0_48():
    g = nx.Graph()
    g.add_edge(0, 1)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CCZ(q0, q1, q2))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        RouteCQC(g)(circuit)

def test_route_cqc_empty_circuit_s1_12_s0_49():
    g = nx.Graph()
    g.add_edge(0, 1)
    circuit = cirq.Circuit()
    result = RouteCQC(g)(circuit)
    assert len(result) == 0

def test_route_cqc_intermediate_measurement_custom_key_raises_s1_13_s0_50():
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.H(q0), cirq.H(q1), cirq.H(q2), cirq.measure(q0, q1, q2, key='custom'), cirq.X(q0))
    with pytest.raises(ValueError, match='custom key'):
        RouteCQC(g)(circuit)

def test_get_one_and_two_qubit_ops_empty_s1_14_s0_51():
    circuit = cirq.Circuit()
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_q == []
    assert single_q == []

def test_cost_returns_tuple_s1_15_s0_52():
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1))
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    mapper = line_initial_mapper.LineInitialMapper(g)
    initial_mapping = mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    cost = RouteCQC._cost(mm, (), [(0, 1)])
    assert isinstance(cost, tuple)
    assert len(cost) == 2

def test_choose_optimal_swap_single_candidate_s1_16_s0_53():
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3))
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    mapper = line_initial_mapper.LineInitialMapper(g)
    initial_mapping = mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    sigma = [((0, 1),)]
    result = RouteCQC._choose_optimal_swap(mm, [[(0, 3)]], 0, 8, sigma)
    assert result == ((0, 1),)

def test_choose_optimal_swap_empty_sigma_s1_17_s0_54():
    g = nx.Graph()
    g.add_edge(0, 1)
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1))
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    mapper = line_initial_mapper.LineInitialMapper(g)
    initial_mapping = mapper.initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    with pytest.raises(IndexError):
        RouteCQC._choose_optimal_swap(mm, [[(0, 1)]], 0, 8, [])

def test_route_cqc_unreachable_qubits_s1_18_s0_55():
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_node(2)
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q0, q2))
    with pytest.raises(Exception):
        RouteCQC(g)(circuit)

def test_replace_swaps_directional_no_swaps_s1_19_s0_56():
    g = nx.DiGraph()
    g.add_edge(0, 1)
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1))
    result = RouteCQC(g)._replace_swaps_with_directional_decomposition(circuit, set())
    assert len(list(result.all_operations())) == len(list(circuit.all_operations()))

# === Segment 1 ===
def test_init_does_not_set_cached_node_count_s1_1():
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.Graph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    cqc = RouteCQC(g)
    assert not hasattr(cqc, '_cached_node_count')
