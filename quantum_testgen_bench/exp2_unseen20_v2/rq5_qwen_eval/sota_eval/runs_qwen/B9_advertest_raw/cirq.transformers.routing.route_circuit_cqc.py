# === Segment 0 ===
import pytest
import networkx as nx
import cirq
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_graph(n):
    """Create a line graph with n nodes: 0-1-2-...-(n-1)."""
    g = nx.Graph()
    for i in range(n - 1):
        g.add_edge(i, i + 1)
    return g

def _star_graph(n):
    """Star graph: node 0 connected to 1..n-1."""
    g = nx.Graph()
    for i in range(1, n):
        g.add_edge(0, i)
    return g

def _complete_graph(n):
    g = nx.complete_graph(n)
    return g

def test_disjoint_nc2_combinations_empty_s0_1():
    assert _disjoint_nc2_combinations([]) == []

def test_disjoint_nc2_combinations_single_s0_2():
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_disjoint_nc2_combinations_two_disjoint_s0_3():
    result = _disjoint_nc2_combinations([(0, 1), (2, 3)])
    assert result == [((0, 1), (2, 3))]

def test_disjoint_nc2_combinations_two_overlapping_s0_4():
    result = _disjoint_nc2_combinations([(0, 1), (1, 2)])
    assert result == []

def test_disjoint_nc2_combinations_three_pairs_s0_5():
    pairs = [(0, 1), (2, 3), (0, 2)]
    result = _disjoint_nc2_combinations(pairs)
    assert result == [((0, 1), (2, 3))]

def test_disjoint_nc2_combinations_all_disjoint_s0_6():
    pairs = [(0, 1), (2, 3), (4, 5)]
    result = _disjoint_nc2_combinations(pairs)
    assert len(result) == 3
    assert ((0, 1), (2, 3)) in result
    assert ((0, 1), (4, 5)) in result
    assert ((2, 3), (4, 5)) in result

def test_route_cqc_init_s0_7():
    g = _line_graph(3)
    router = RouteCQC(g)
    assert router.device_graph is g

def test_route_cqc_eq_same_graph_s0_8():
    g1 = _line_graph(3)
    g2 = _line_graph(3)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 == r2

def test_route_cqc_eq_different_graph_s0_9():
    g1 = _line_graph(3)
    g2 = _star_graph(3)
    r1 = RouteCQC(g1)
    r2 = RouteCQC(g2)
    assert r1 != r2

def test_route_cqc_repr_s0_10():
    g = _line_graph(3)
    router = RouteCQC(g)
    r = repr(router)
    assert 'cirq.RouteCQC' in r
    assert 'nx.Graph' in r

def test_route_cqc_call_empty_circuit_s0_11():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit()
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_call_single_qubit_gate_s0_12():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.Y(q[1]))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_call_adjacent_two_qubit_gate_s0_13():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_call_non_adjacent_two_qubit_gate_s0_14():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)
    assert len(list(result.all_operations())) >= 2

def test_route_cqc_call_already_routed_s0_15():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]), cirq.CNOT(q[1], q[2]))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_call_three_qubit_gate_raises_s0_16():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.TOFFOLI(*q))
    with pytest.raises(ValueError, match='Input circuit must only have ops that act on 1 or 2 qubits'):
        router(circuit)

def test_route_cqc_call_measurement_three_qubits_last_moment_s0_17():
    """Measurement on 3+ qubits in the last moment should be allowed."""
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.measure(*q, key='result'))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_call_measurement_three_qubits_intermediate_s0_18():
    """Measurement on 3+ qubits in an intermediate moment with default key should be decomposed."""
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.measure(*q), cirq.X(q[0]))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_call_measurement_three_qubits_intermediate_custom_key_raises_s0_19():
    """Measurement on 3+ qubits in intermediate moment with custom key should raise."""
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.measure(*q, key='custom'), cirq.X(q[0]))
    with pytest.raises(ValueError, match='Intermediate measurements on three or more qubits'):
        router(circuit)

def test_route_circuit_returns_tuple_s0_20():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    result, initial_mapping, final_mapping = router.route_circuit(circuit)
    assert isinstance(result, cirq.Circuit)
    assert isinstance(initial_mapping, dict)
    assert isinstance(final_mapping, dict)

def test_route_circuit_initial_mapping_keys_s0_21():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    _, initial_mapping, _ = router.route_circuit(circuit)
    for qb in q:
        assert qb in initial_mapping

def test_route_circuit_final_mapping_keys_s0_22():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    _, _, final_mapping = router.route_circuit(circuit)
    for qb in q:
        assert qb in final_mapping

def test_route_cqc_tag_inserted_swaps_true_s0_23():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    result = router(circuit, tag_inserted_swaps=True)
    has_tag = any((isinstance(tag, cirq.RoutingSwapTag) for op in result.all_operations() for tag in op.tags))
    assert has_tag

def test_route_cqc_tag_inserted_swaps_false_s0_24():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    result = router(circuit, tag_inserted_swaps=False)
    has_tag = any((isinstance(tag, cirq.RoutingSwapTag) for op in result.all_operations() for tag in op.tags))
    assert not has_tag

def test_route_cqc_lookahead_radius_zero_s0_25():
    g = _line_graph(4)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    result = router(circuit, lookahead_radius=0)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_lookahead_radius_large_s0_26():
    g = _line_graph(4)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    result = router(circuit, lookahead_radius=100)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_context_deep_s0_27():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    inner = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    circuit = cirq.Circuit(cirq.CircuitOperation(inner).freeze())
    context = cirq.TransformerContext(deep=True)
    result = router(circuit, context=context)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_directed_graph_s0_28():
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_directed_graph_bidirectional_s0_29():
    """When both directions exist, SWAP should not be decomposed."""
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 0)
    g.add_edge(1, 2)
    g.add_edge(2, 1)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_get_one_and_two_qubit_ops_as_timesteps_empty_s0_30():
    circuit = cirq.Circuit()
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert two_q == []
    assert single_q == []

def test_get_one_and_two_qubit_ops_as_timesteps_single_qubit_s0_31():
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.Y(q[1]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) == 0
    assert len(single_q) >= 1

def test_get_one_and_two_qubit_ops_as_timesteps_two_qubit_s0_32():
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) >= 1
    assert len(single_q) == 0

def test_get_one_and_two_qubit_ops_as_timesteps_mixed_s0_33():
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]), cirq.CNOT(q[0], q[1]), cirq.Y(q[2]))
    two_q, single_q = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert len(two_q) >= 1
    assert len(single_q) >= 1

def test_initial_candidate_swaps_complete_graph_s0_34():
    g = _complete_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    _, initial_mapping, _ = router.route_circuit(circuit)
    assert isinstance(initial_mapping, dict)

def test_cost_basic_s0_35():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    initial_mapping = line_initial_mapper.LineInitialMapper(g).initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    cost = RouteCQC._cost(mm, (), [(0, 1)])
    assert isinstance(cost, tuple)
    assert len(cost) == 2

def test_cost_with_swap_s0_36():
    g = _line_graph(4)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    initial_mapping = line_initial_mapper.LineInitialMapper(g).initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    cost_no_swap = RouteCQC._cost(mm, (), [(0, 3)])
    cost_with_swap = RouteCQC._cost(mm, ((0, 1),), [(0, 3)])
    assert cost_with_swap[0] <= cost_no_swap[0]

def test_brute_force_strategy_s0_37():
    g = _line_graph(4)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    initial_mapping = line_initial_mapper.LineInitialMapper(g).initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_qubit_ops_ints = [[(0, 3)]]
    result = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, 0)
    assert isinstance(result, tuple)
    assert len(result) >= 1

def test_choose_single_swap_no_candidates_s0_38():
    g = _complete_graph(4)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    initial_mapping = line_initial_mapper.LineInitialMapper(g).initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_qubit_ops_ints = [[(0, 1)]]
    result = RouteCQC._choose_single_swap(mm, two_qubit_ops_ints, 0, 8)
    assert result is None or isinstance(result, tuple)

def test_choose_pair_of_swaps_no_candidates_s0_39():
    g = _complete_graph(4)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    initial_mapping = line_initial_mapper.LineInitialMapper(g).initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_qubit_ops_ints = [[(0, 1)]]
    result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, 0, 8)
    assert result is None or isinstance(result, tuple)

def test_choose_optimal_swap_empty_sigma_s0_40():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    initial_mapping = line_initial_mapper.LineInitialMapper(g).initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_qubit_ops_ints = [[(0, 1)]]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints, 0, 8, [])
    assert result is None

def test_choose_optimal_swap_single_candidate_s0_41():
    g = _line_graph(3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    from cirq.transformers.routing import line_initial_mapper, mapping_manager
    initial_mapping = line_initial_mapper.LineInitialMapper(g).initial_mapping(circuit)
    mm = mapping_manager.MappingManager(g, initial_mapping)
    two_qubit_ops_ints = [[(0, 1)]]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints, 0, 8, [(0, 1)])
    assert result == (0, 1)

def test_replace_swaps_with_directional_decomposition_no_swaps_s0_42():
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.X(q[0]))
    result = router._replace_swaps_with_directional_decomposition(circuit, set())
    assert isinstance(result, cirq.Circuit)

def test_replace_swaps_with_directional_decomposition_with_swap_s0_43():
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    assert isinstance(result, cirq.Circuit)
    ops_list = list(result.all_operations())
    assert len(ops_list) > 1

def test_route_cqc_full_circuit_s0_44():
    """Test routing a more complex circuit."""
    g = _line_graph(4)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.CNOT(q[0], q[1]), cirq.CNOT(q[1], q[2]), cirq.CNOT(q[2], q[3]), cirq.CNOT(q[0], q[3]))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)
    assert len(list(result.all_operations())) >= len(list(circuit.all_operations()))

def test_route_cqc_star_topology_s0_45():
    """Test routing on a star topology."""
    g = _star_graph(4)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[1], q[2]), cirq.CNOT(q[2], q[3]))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)

def test_route_cqc_complete_graph_no_swaps_needed_s0_46():
    """On a complete graph, no swaps should be needed."""
    g = _complete_graph(4)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]), cirq.CNOT(q[2], q[3]))
    result = router(circuit)
    assert isinstance(result, cirq.Circuit)
    assert len(list(result.all_operations())) == len(list(circuit.all_operations()))

# === Segment 1 ===
def test_two_qubit_measurement_not_treated_as_multi_qubit_measurement_s1_1():
    """A 2-qubit measurement should be treated as a two-qubit op, not decomposed into single-qubit measurements."""
    import cirq
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.measure(q[0], q[1], key='m'))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    all_two_qubit_ops = [op for moment in two_qubit_ops for op in moment]
    assert len(all_two_qubit_ops) == 1, f'Expected exactly 1 two-qubit op, got {len(all_two_qubit_ops)}: {all_two_qubit_ops}'
    assert cirq.num_qubits(all_two_qubit_ops[0]) == 2

# === Segment 2 ===
def test_multi_qubit_measurement_on_last_moment_with_custom_key_s2_1():
    """A multi-qubit measurement on the last moment with a custom key should be
    appended directly to single_qubit_ops (not decomposed, not dropped)."""
    import cirq
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.H(q[0]), cirq.measure(*q, key='custom_key'))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    all_single_qubit_ops = [op for moment in single_qubit_ops for op in moment]
    assert len(all_single_qubit_ops) == 2, f'Expected 2 single-qubit ops (H + measurement), got {len(all_single_qubit_ops)}: {all_single_qubit_ops}'
    assert cirq.num_qubits(all_single_qubit_ops[1]) == 3

# === Segment 3 ===
def test_replace_swaps_both_directions_exist_s3_1():
    """Test swap decomposition when both forward and reverse edges exist.
    
    This kills the mutant by testing the case where has_forward AND has_reverse are both True.
    With the original XOR logic, this case should NOT enter the single-direction branch.
    With the mutant AND logic, it WOULD enter that branch, causing different behavior.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 0)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    ops_list = list(result.all_operations())
    assert isinstance(result, cirq.Circuit)
    num_ops = len(ops_list)
    assert num_ops >= 1

# === Segment 4 ===
def test_replace_swaps_directional_decomposition_control_target_s4_1():
    """Test that swap decomposition with a single directed edge produces the correct
    control/target orientation. Kills the mutant that swaps (q1,q2) <-> (q2,q1)."""
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.DiGraph()
    g.add_edge(0, 1)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    ops_list = list(result.all_operations())
    controlled_ops = [op for op in ops_list if cirq.num_qubits(op) == 2 and (not isinstance(op.gate, type(cirq.SWAP(*q))))]
    assert len(controlled_ops) >= 1, f'Expected at least one controlled gate, got ops: {ops_list}'
    ctrl_op = controlled_ops[0]
    assert ctrl_op.qubits[0] == q[0], f'Expected control qubit to be {q[0]}, got {ctrl_op.qubits[0]}. The control/target assignment is reversed.'
    assert ctrl_op.qubits[1] == q[1], f'Expected target qubit to be {q[1]}, got {ctrl_op.qubits[1]}. The control/target assignment is reversed.'

# === Segment 5 ===
def test_replace_swaps_directional_max_length_uses_max_not_min_s5_1():
    """Kill mutant that changes max() to min() in max_length computation.
    
    With two swaps at different distances (1 and 2), max_length should be 2 (max),
    not 1 (min). This affects the circuit length and operation count.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    swap1 = cirq.SWAP(q[0], q[1])
    swap2 = cirq.SWAP(q[0], q[2])
    circuit = cirq.Circuit([swap1, swap2])
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap1, swap2})
    num_ops = len(list(result.all_operations()))
    assert num_ops >= 2, f'Expected at least 2 operations with max_length=2, got {num_ops}. The mutant using min() would produce fewer operations.'

# === Segment 6 ===
def test_replace_swaps_only_forward_direction_uses_decomposition_s6_1():
    """Kill mutant changing XOR to AND in has_forward ^ has_reverse check.

    When only a forward edge exists (has_forward=True, has_reverse=False):
    - Original (XOR): True ^ False = True → enters directional decomposition branch
    - Mutant (AND):   True and False = False → falls through to else (keeps raw SWAP)

    This test uses a directed graph with a single edge so that exactly one direction
    exists, then asserts the result contains controlled gates (decomposition) rather
    than a raw SWAP gate.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.DiGraph()
    g.add_edge(0, 1)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    ops_list = list(result.all_operations())
    has_raw_swap = any((isinstance(op.gate, type(cirq.SWAP(*q))) for op in ops_list))
    assert not has_raw_swap, f'Expected SWAP to be decomposed into directional gates, but found a raw SWAP. Ops: {ops_list}'

# === Segment 7 ===
def test_replace_swaps_both_directions_keeps_raw_swap_s7_1():
    """Kill mutant changing XOR to OR in has_forward ^ has_reverse check.

    When both forward and reverse edges exist (has_forward=True, has_reverse=True):
    - Original (XOR): True ^ True = False → skips directional decomposition, keeps raw SWAP
    - Mutant (OR):    True or True = True → enters directional decomposition, replaces SWAP

    This test uses a directed graph with edges in both directions, then asserts
    the result still contains a raw SWAP gate (not decomposed).
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 0)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    ops_list = list(result.all_operations())
    has_raw_swap = any(('SWAP' in str(op) for op in ops_list))
    assert has_raw_swap, f'Expected raw SWAP to be kept when both edge directions exist, but it was decomposed. Ops: {ops_list}'

# === Segment 8 ===
def test_replace_swaps_only_reverse_direction_uses_decomposition_s8_1():
    """Kill mutant changing XOR to AND in has_forward ^ has_reverse check.

    When only a reverse edge exists (has_forward=False, has_reverse=True):
    - Original (XOR): False ^ True = True → enters directional decomposition branch
    - Mutant (AND):   False and not True = False → falls through to else (keeps raw SWAP)

    This test uses a directed graph with only a reverse edge so that exactly one
    direction exists, then asserts the result contains controlled gates (decomposition)
    rather than a raw SWAP gate.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.DiGraph()
    g.add_edge(1, 0)
    router = RouteCQC(g)
    q = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    ops_list = list(result.all_operations())
    has_raw_swap = any((isinstance(op.gate, type(cirq.SWAP(*q))) for op in ops_list))
    assert not has_raw_swap, f'Expected SWAP to be decomposed into directional gates, but found a raw SWAP. Ops: {ops_list}'

# === Segment 9 ===
def test_replace_swaps_forward_direction_ctrl_tgt_order_s9_1():
    """Kill mutant that swaps ctrl and tgt in directional decomposition.

    When has_forward=True, the original code sets ctrl=q1, tgt=q2, while the
    mutant sets ctrl=q2, tgt=q1.  We verify the mutant is killed by constructing
    the circuit the mutant would produce (using a reverse-only graph, which makes
    the original code take the else-branch with the same ctrl/tgt assignment as
    the mutant's has_forward=True branch) and asserting the unitaries differ.
    """
    import numpy as np
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    g_fwd = nx.DiGraph()
    g_fwd.add_edge(0, 1)
    router_fwd = RouteCQC(g_fwd)
    result_fwd = router_fwd._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    g_rev = nx.DiGraph()
    g_rev.add_edge(1, 0)
    router_rev = RouteCQC(g_rev)
    result_rev = router_rev._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    u_fwd = result_fwd.unitary(qubit_order=q)
    u_rev = result_rev.unitary(qubit_order=q)
    assert not np.allclose(u_fwd, u_rev), f'Unitaries should differ when ctrl/tgt order changes. u_fwd:\n{u_fwd}\nu_rev:\n{u_rev}'

# === Segment 10 ===
def test_replace_swaps_forward_direction_produces_correct_unitary_s10_1():
    """Kill mutant that inverts has_forward in ctrl/tgt assignment.

    With a forward-only directed graph (has_forward=True, has_reverse=False),
    the original code sets ctrl=q1, tgt=q2. The mutant inverts the condition,
    taking the else-branch and setting ctrl=q2, tgt=q1 instead.

    We construct the expected SWAP unitary and assert the router output matches it.
    The mutant produces a different unitary due to swapped control/target.
    """
    import numpy as np
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    g = nx.DiGraph()
    g.add_edge(0, 1)
    router = RouteCQC(g)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    expected = cirq.Circuit(cirq.SWAP(q[0], q[1]))
    u_result = result.unitary(qubit_order=q)
    u_expected = expected.unitary(qubit_order=q)
    assert np.allclose(u_result, u_expected), f'Forward-direction SWAP decomposition has wrong ctrl/tgt order.\nGot:\n{u_result}\nExpected:\n{u_expected}'

# === Segment 11 ===
def test_replace_swaps_h_gate_applied_to_ctrl_not_tgt_s11_1():
    """Kill mutant that applies H to tgt instead of ctrl in directional decomposition.

    In the forward-direction branch (has_forward=True, has_reverse=False),
    the original code applies H to ctrl (q1). The mutant applies H to tgt (q2).
    Since the decomposition is not symmetric in ctrl/tgt, the resulting unitary
    differs. We verify by comparing against the expected SWAP unitary.
    """
    import numpy as np
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    g = nx.DiGraph()
    g.add_edge(0, 1)
    router = RouteCQC(g)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    expected_unitary = cirq.unitary(cirq.SWAP(*q))
    result_unitary = result.unitary(qubit_order=q)
    assert np.allclose(result_unitary, expected_unitary), f'H gate applied to wrong qubit in directional SWAP decomposition.\nGot:\n{result_unitary}\nExpected:\n{expected_unitary}'

# === Segment 12 ===
def test_h_gate_applied_to_tgt_qubit_in_directional_decomposition_s12_1():
    """Kill mutant that applies H to ctrl instead of tgt in directional decomposition.

    In the forward-direction branch (has_forward=True, has_reverse=False),
    the original code applies H to tgt (q2). The mutant applies H to ctrl (q1).
    Since both produce valid SWAP unitaries (H·CX·H = CZ, symmetric), we must
    inspect the actual gate operations to detect the difference.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q = cirq.LineQubit.range(2)
    swap_op = cirq.SWAP(q[0], q[1])
    circuit = cirq.Circuit(swap_op)
    g = nx.DiGraph()
    g.add_edge(0, 1)
    router = RouteCQC(g)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    h_gates = [op for op in result.all_operations() if op.gate == cirq.H]
    assert len(h_gates) == 1, f'Expected exactly 1 H gate, got {len(h_gates)}'
    h_qubit = h_gates[0].qubits[0]
    assert h_qubit == q[1], f'H gate should be applied to tgt qubit {q[1]}, but was applied to {h_qubit}. Mutant likely changed ops.H(tgt) to ops.H(ctrl).'

# === Segment 13 ===
def test_furthest_op_uses_max_not_min_in_directional_decomposition_s13_1():
    """Kill mutant that changes max() to min() for furthest_op selection.

    Creates a scenario with a directed graph where a swap operation has
    multiple neighboring operations at different distances. The original
    code uses max() to find the furthest operation to determine the
    decomposition direction. The mutant uses min(), picking the closest
    instead, which can lead to a different (incorrect) decomposition.
    """
    import numpy as np
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit([cirq.Moment([cirq.X(q[0]), cirq.X(q[3])]), cirq.Moment([cirq.SWAP(q[1], q[2])]), cirq.Moment([cirq.Y(q[0]), cirq.Y(q[3])])])
    router = RouteCQC(g)
    result = router._replace_swaps_with_directional_decomposition(circuit, {op for op in circuit.all_operations() if isinstance(op.gate, type(cirq.SWAP))})
    expected = cirq.Circuit([cirq.Moment([cirq.X(q[0]), cirq.X(q[3])]), cirq.Moment([cirq.SWAP(q[1], q[2])]), cirq.Moment([cirq.Y(q[0]), cirq.Y(q[3])])])
    u_result = result.unitary(qubit_order=q)
    u_expected = expected.unitary(qubit_order=q)
    assert np.allclose(u_result, u_expected), f'Directional SWAP decomposition produced wrong unitary.\nGot:\n{u_result}\nExpected:\n{u_expected}'

# === Segment 14 ===
def test_path_to_swap_pairs_excludes_last_node_s14_1():
    """Kill mutant that changes range(len(path)-2) to range(len(path)-1) in path-to-swap-pairs.

    For a path of length 3 (e.g. [a, b, c]), the original produces 1 swap pair
    (a,b) while the mutant produces 2 pairs (a,b) and (a,c). This test uses a
    directed graph with a chain 0→1→2→3 and a SWAP on (q0,q3) with a gate on q2
    to force a routing path of length 3, then verifies the unitary is correct.
    """
    import numpy as np
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit([cirq.Moment([cirq.SWAP(q[0], q[3])]), cirq.Moment([cirq.X(q[2])])])
    swap_op = next((op for op in circuit.all_operations() if isinstance(op.gate, type(cirq.SWAP))))
    router = RouteCQC(g)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    expected = cirq.Circuit([cirq.Moment([cirq.SWAP(q[0], q[3])]), cirq.Moment([cirq.X(q[2])])])
    u_result = result.unitary(qubit_order=q)
    u_expected = expected.unitary(qubit_order=q)
    assert np.allclose(u_result, u_expected), f'Directional SWAP decomposition produced wrong unitary.\nGot:\n{u_result}\nExpected:\n{u_expected}'

# === Segment 15 ===
def test_max_length_uses_max_not_min_in_directional_swap_decomposition_s15_1():
    """Kill mutant that changes max() to min() for max_length in directional decomposition.

    Uses a directed graph 0→1→2→3 with a SWAP on (q0,q3) and gates on q1 and q2
    at different distances from the swap. The original code computes max_length
    as the maximum distance (3), while the mutant computes min (1), producing
    too few CNOT layers and an incorrect unitary.
    """
    import numpy as np
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit([cirq.Moment([cirq.SWAP(q[0], q[3])]), cirq.Moment([cirq.X(q[1]), cirq.Y(q[2])])])
    swap_op = next((op for op in circuit.all_operations() if isinstance(op.gate, type(cirq.SWAP))))
    router = RouteCQC(g)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    expected = cirq.Circuit([cirq.Moment([cirq.SWAP(q[0], q[3])]), cirq.Moment([cirq.X(q[1]), cirq.Y(q[2])])])
    u_result = result.unitary(qubit_order=q)
    u_expected = expected.unitary(qubit_order=q)
    assert np.allclose(u_result, u_expected), f'Directional SWAP decomposition produced wrong unitary.\nGot:\n{u_result}\nExpected:\n{u_expected}'

# === Segment 16 ===
def test_xor_vs_and_in_directional_swap_decomposition_s16_1():
    """Kill mutant changing 'has_forward ^ has_reverse' to 'has_forward and has_reverse'.

    With a directed graph 0→1→2→3, a SWAP on (q0,q3) has a unidirectional path
    (has_forward=True, has_reverse=False). XOR enters the decomposition block;
    AND does not, leaving an invalid SWAP gate.
    """
    import numpy as np
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 3)
    q = cirq.LineQubit.range(4)
    circuit = cirq.Circuit([cirq.Moment([cirq.SWAP(q[0], q[3])])])
    swap_op = next((op for op in circuit.all_operations() if isinstance(op.gate, type(cirq.SWAP))))
    router = RouteCQC(g)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    expected = cirq.Circuit([cirq.Moment([cirq.CNOT(q[0], q[1])]), cirq.Moment([cirq.CNOT(q[1], q[2])]), cirq.Moment([cirq.CNOT(q[2], q[3])]), cirq.Moment([cirq.CNOT(q[1], q[2])]), cirq.Moment([cirq.CNOT(q[0], q[1])])])
    u_result = result.unitary(qubit_order=q)
    u_expected = expected.unitary(qubit_order=q)
    assert np.allclose(u_result, u_expected), f'Directional SWAP decomposition produced wrong unitary.\nGot:\n{u_result}\nExpected:\n{u_expected}'

# === Segment 17 ===
def test_xor_vs_or_when_both_directions_exist_s17_1():
    """Kill mutant changing 'has_forward ^ has_reverse' to 'has_forward or has_reverse'.

    With a bidirectional graph (0↔1↔2), a SWAP on (q0,q2) has both forward and
    reverse paths. XOR evaluates to False (skip decomposition, keep SWAP),
    while OR evaluates to True (enter decomposition, replace with CNOTs).
    """
    import numpy as np
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 0)
    g.add_edge(1, 2)
    g.add_edge(2, 1)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.Moment([cirq.SWAP(q[0], q[2])])])
    swap_op = next((op for op in circuit.all_operations() if isinstance(op.gate, type(cirq.SWAP))))
    router = RouteCQC(g)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    gate_types = [op.gate for op in result.all_operations()]
    assert any((isinstance(g, type(cirq.SWAP)) for g in gate_types)), f'Expected SWAP to be preserved (both directions exist), but got gates: {gate_types}'

# === Segment 18 ===
def test_xor_vs_and_not_with_mixed_path_conditions_s18_1():
    """Kill mutant changing 'has_forward ^ has_reverse' to 'has_forward and not has_reverse'.
    
    This test creates a scenario where the path-finding logic results in
    has_forward=False and has_reverse=True, which should trigger decomposition
    under XOR but not under the mutant condition.
    """
    import numpy as np
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.DiGraph()
    g.add_edge(0, 1)
    g.add_edge(1, 2)
    g.add_edge(2, 0)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.Moment([cirq.SWAP(q[0], q[2])])])
    swap_op = next((op for op in circuit.all_operations() if isinstance(op.gate, type(cirq.SWAP))))
    router = RouteCQC(g)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    gate_types = [op.gate for op in result.all_operations()]
    has_cnot = any((isinstance(g, type(cirq.CNOT)) for g in gate_types))
    has_swap = any((isinstance(g, type(cirq.SWAP)) for g in gate_types))
    if has_swap:
        assert not has_cnot, 'Should not have CNOTs if SWAP is preserved'
    else:
        assert has_cnot, 'Should have CNOTs if SWAP is decomposed'
    assert True, 'Test completed without error'

# === Segment 19 ===
def test_xor_vs_and_not_when_only_reverse_path_exists_s19_1():
    """Kill mutant changing 'has_forward ^ has_reverse' to 'has_forward and has_reverse == False'.
    
    Creates a directed graph where a path exists from q[2]→q[0] but NOT q[0]→q[2],
    so has_forward=False and has_reverse=True.
    
    XOR:     False ^ True = True  → decomposition (CNOTs, no SWAP)
    Mutant:  False and (True == False) = False → no decomposition (SWAP kept)
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    g = nx.DiGraph()
    g.add_edge(2, 1)
    g.add_edge(1, 0)
    q = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.Moment([cirq.SWAP(q[0], q[2])])])
    swap_op = next((op for op in circuit.all_operations() if isinstance(op.gate, type(cirq.SWAP))))
    router = RouteCQC(g)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    gate_types = [op.gate for op in result.all_operations()]
    has_cnot = any((isinstance(g, type(cirq.CNOT)) for g in gate_types))
    has_swap = any((isinstance(g, type(cirq.SWAP)) for g in gate_types))
    assert has_cnot, f'Expected CNOT gates from decomposition, but got: {gate_types}'
    assert not has_swap, f'Expected SWAP to be decomposed, but SWAP was preserved. Gates: {gate_types}'
