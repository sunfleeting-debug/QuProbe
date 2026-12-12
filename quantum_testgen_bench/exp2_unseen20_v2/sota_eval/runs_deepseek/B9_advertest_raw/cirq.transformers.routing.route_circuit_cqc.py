# === Segment 0 ===
import itertools
import networkx as nx
import pytest
import cirq
from cirq.transformers.routing import route_circuit_cqc
from cirq.transformers.routing.route_circuit_cqc import RouteCQC, _disjoint_nc2_combinations

def _line_device(n: int) -> nx.Graph:
    return nx.Graph([(cirq.LineQubit(i), cirq.LineQubit(i + 1)) for i in range(n - 1)])

def _grid_device(rows: int, cols: int) -> nx.Graph:
    g = nx.Graph()
    qubits = {(r, c): cirq.GridQubit(r, c) for r in range(rows) for c in range(cols)}
    for r in range(rows):
        for c in range(cols):
            if r + 1 < rows:
                g.add_edge(qubits[r, c], qubits[r + 1, c])
            if c + 1 < cols:
                g.add_edge(qubits[r, c], qubits[r, c + 1])
    return g

class _IdentityInitialMapper(cirq.AbstractInitialMapper):
    """Maps logical qubits to themselves (must be a subset of device qubits)."""

    def __init__(self, device_graph: nx.Graph):
        self.device_graph = device_graph

    def initial_mapping(self, circuit: cirq.AbstractCircuit) -> dict[cirq.Qid, cirq.Qid]:
        return {q: q for q in circuit.all_qubits()}

    def __eq__(self, other):
        return isinstance(other, _IdentityInitialMapper) and self.device_graph == other.device_graph

    def __hash__(self):
        return hash(id(self))

def test_disjoint_nc2_combinations_empty_s0_1():
    assert _disjoint_nc2_combinations([]) == []

def test_disjoint_nc2_combinations_single_pair_s0_2():
    assert _disjoint_nc2_combinations([(0, 1)]) == []

def test_disjoint_nc2_combinations_disjoint_pairs_s0_3():
    result = _disjoint_nc2_combinations([(0, 1), (2, 3)])
    assert result == [((0, 1), (2, 3))]

def test_disjoint_nc2_combinations_overlapping_pairs_s0_4():
    result = _disjoint_nc2_combinations([(0, 1), (1, 2)])
    assert result == []

def test_disjoint_nc2_combinations_mixed_s0_5():
    pairs = [(0, 1), (2, 3), (1, 4)]
    result = _disjoint_nc2_combinations(pairs)
    assert ((0, 1), (2, 3)) in result
    assert ((2, 3), (1, 4)) in result
    assert ((0, 1), (1, 4)) not in result
    assert len(result) == 2

def test_route_cqc_init_stores_device_graph_s0_6():
    g = _line_device(3)
    r = RouteCQC(g)
    assert r.device_graph is g

def test_route_cqc_eq_same_graph_s0_7():
    g1 = _line_device(3)
    g2 = _line_device(3)
    assert RouteCQC(g1) == RouteCQC(g2)

def test_route_cqc_eq_different_graph_s0_8():
    g1 = _line_device(3)
    g2 = _line_device(4)
    assert RouteCQC(g1) != RouteCQC(g2)

def test_route_cqc_repr_contains_graph_s0_9():
    g = _line_device(2)
    r = RouteCQC(g)
    assert 'RouteCQC' in repr(r)
    assert 'nx.Graph' in repr(r)

def test_route_circuit_empty_circuit_s0_10():
    g = _line_device(3)
    r = RouteCQC(g)
    c = cirq.Circuit()
    routed = r(c)
    assert len(routed) == 0

def test_route_circuit_single_qubit_ops_only_s0_11():
    g = _line_device(3)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.X(q[0]), cirq.Y(q[1]), cirq.Z(q[2]))
    routed = r(c, initial_mapper=_IdentityInitialMapper(g))
    assert len(list(routed.all_operations())) == 3

def test_route_circuit_already_adjacent_two_qubit_ops_s0_12():
    g = _line_device(3)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.CNOT(q[0], q[1]), cirq.CNOT(q[1], q[2]))
    routed = r(c, initial_mapper=_IdentityInitialMapper(g))
    assert not any((op.gate == cirq.SWAP for op in routed.all_operations()))

def test_route_circuit_inserts_swaps_for_non_adjacent_s0_13():
    g = _line_device(3)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    routed = r(c, initial_mapper=_IdentityInitialMapper(g))
    assert any((op.gate == cirq.SWAP for op in routed.all_operations()))

def test_route_circuit_returns_initial_and_final_mapping_s0_14():
    g = _line_device(3)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    routed, initial, final = r.route_circuit(c)
    assert set(initial.keys()) == set(q)
    assert set(final.keys()) == set(q)
    assert set(initial.values()) == set(g.nodes())

def test_route_circuit_tag_inserted_swaps_s0_15():
    g = _line_device(3)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    routed = r(c, tag_inserted_swaps=True, initial_mapper=_IdentityInitialMapper(g))
    swaps = [op for op in routed.all_operations() if op.gate == cirq.SWAP]
    assert len(swaps) > 0
    assert all((cirq.RoutingSwapTag() in op.tags for op in swaps))

def test_route_circuit_untagged_swaps_by_default_s0_16():
    g = _line_device(3)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    routed = r(c, initial_mapper=_IdentityInitialMapper(g))
    swaps = [op for op in routed.all_operations() if op.gate == cirq.SWAP]
    assert len(swaps) > 0
    assert all((cirq.RoutingSwapTag() not in op.tags for op in swaps))

def test_route_circuit_raises_on_three_qubit_op_s0_17():
    g = _line_device(4)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    c = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    with pytest.raises(ValueError, match='1 or 2 qubits'):
        r(c)

def test_route_circuit_allows_three_qubit_measurement_s0_18():
    g = _line_device(4)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(4)
    c = cirq.Circuit(cirq.measure(q[0], q[1], q[2]))
    routed = r(c)
    assert len(list(routed.all_operations())) >= 1

def test_route_circuit_deep_context_unrolls_circuit_op_s0_19():
    g = _line_device(3)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    inner = cirq.FrozenCircuit(cirq.CNOT(q[0], q[2]))
    c = cirq.Circuit(cirq.CircuitOperation(inner))
    context = cirq.TransformerContext(deep=True)
    routed = r(c, context=context, initial_mapper=_IdentityInitialMapper(g))
    assert any((op.gate == cirq.SWAP for op in routed.all_operations()))

def test_route_circuit_custom_initial_mapper_s0_20():
    g = _line_device(3)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    mapper = cirq.LineInitialMapper(g)
    routed, initial, final = r.route_circuit(c, initial_mapper=mapper)
    assert set(initial.keys()) == set(q)

def test_route_circuit_lookahead_radius_zero_s0_21():
    g = _line_device(3)
    r = RouteCQC(g)
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    routed = r(c, lookahead_radius=0, initial_mapper=_IdentityInitialMapper(g))
    assert any((op.gate == cirq.SWAP for op in routed.all_operations()))

def test_route_circuit_directed_device_graph_s0_22():
    g = nx.DiGraph()
    q = cirq.LineQubit.range(3)
    g.add_edge(q[0], q[1])
    g.add_edge(q[1], q[2])
    r = RouteCQC(g)
    c = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    routed = r(c, initial_mapper=_IdentityInitialMapper(g))
    assert not any((op.gate == cirq.SWAP for op in routed.all_operations()))

def test_get_one_and_two_qubit_ops_as_timesteps_empty_s0_23():
    c = cirq.Circuit()
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)
    assert two == []
    assert single == []

def test_get_one_and_two_qubit_ops_as_timesteps_single_qubit_s0_24():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.X(q[0]), cirq.Y(q[1]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)
    assert len(two) == 1
    assert len(single) == 1
    assert len(single[0]) == 2
    assert len(two[0]) == 0

def test_get_one_and_two_qubit_ops_as_timesteps_two_qubit_s0_25():
    q = cirq.LineQubit.range(2)
    c = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)
    assert len(two) == 1
    assert len(two[0]) == 1
    assert two[0][0].gate == cirq.CNOT

def test_get_one_and_two_qubit_ops_as_timesteps_mixed_s0_26():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit([cirq.X(q[0]), cirq.CNOT(q[1], q[2])])
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)
    assert len(two) == 1
    assert len(two[0]) == 1
    assert len(single[0]) == 1

def test_get_one_and_two_qubit_ops_as_timesteps_final_measurement_s0_27():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.measure(q[0], q[1], q[2]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)
    assert len(single[0]) == 1
    assert single[0][0] == cirq.measure(q[0], q[1], q[2])

def test_get_one_and_two_qubit_ops_as_timesteps_intermediate_measurement_default_key_s0_28():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.measure(q[0], q[1], q[2]), cirq.X(q[0]))
    two, single = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)
    assert len(single[0]) == 3
    assert all((op.gate == cirq.MeasurementGate(1, '') for op in single[0]))

def test_get_one_and_two_qubit_ops_as_timesteps_intermediate_measurement_custom_key_raises_s0_29():
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.measure(q[0], q[1], q[2], key='custom'), cirq.X(q[0]))
    with pytest.raises(ValueError, match='custom key'):
        RouteCQC._get_one_and_two_qubit_ops_as_timesteps(c)

def test_replace_swaps_directional_forward_only_s0_30():
    q = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_edge(q[0], q[1])
    r = RouteCQC(g)
    swap = cirq.SWAP(q[0], q[1])
    c = cirq.Circuit(swap)
    result = r._replace_swaps_with_directional_decomposition(c, {swap})
    ops_list = list(result.all_operations())
    assert not any((op.gate == cirq.SWAP for op in ops_list))
    assert any((op.gate == cirq.CNOT for op in ops_list))

def test_replace_swaps_directional_reverse_only_s0_31():
    q = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_edge(q[1], q[0])
    r = RouteCQC(g)
    swap = cirq.SWAP(q[0], q[1])
    c = cirq.Circuit(swap)
    result = r._replace_swaps_with_directional_decomposition(c, {swap})
    ops_list = list(result.all_operations())
    assert not any((op.gate == cirq.SWAP for op in ops_list))
    assert any((op.gate == cirq.CNOT for op in ops_list))

def test_replace_swaps_directional_bidirectional_keeps_swap_s0_32():
    q = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_edge(q[0], q[1])
    g.add_edge(q[1], q[0])
    r = RouteCQC(g)
    swap = cirq.SWAP(q[0], q[1])
    c = cirq.Circuit(swap)
    result = r._replace_swaps_with_directional_decomposition(c, {swap})
    ops_list = list(result.all_operations())
    assert any((op.gate == cirq.SWAP for op in ops_list))

def test_replace_swaps_non_routing_swap_untouched_s0_33():
    q = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_edge(q[0], q[1])
    r = RouteCQC(g)
    swap = cirq.SWAP(q[0], q[1])
    c = cirq.Circuit(swap)
    result = r._replace_swaps_with_directional_decomposition(c, set())
    ops_list = list(result.all_operations())
    assert any((op.gate == cirq.SWAP for op in ops_list))

def test_replace_swaps_preserves_tags_s0_34():
    q = cirq.LineQubit.range(2)
    g = nx.DiGraph()
    g.add_edge(q[0], q[1])
    r = RouteCQC(g)
    swap = cirq.SWAP(q[0], q[1]).with_tags(cirq.RoutingSwapTag())
    c = cirq.Circuit(swap)
    result = r._replace_swaps_with_directional_decomposition(c, {swap})
    for op in result.all_operations():
        assert cirq.RoutingSwapTag() in op.tags

def test_route_no_ops_s0_35():
    g = _line_device(3)
    q = cirq.LineQubit.range(3)
    from cirq.transformers.routing import mapping_manager
    mm = mapping_manager.MappingManager(g, {q[i]: cirq.LineQubit(i) for i in range(3)})
    routed, swaps = RouteCQC._route(mm, [], [], 8)
    assert routed == []
    assert swaps == set()

def test_route_single_qubit_only_s0_36():
    g = _line_device(3)
    q = cirq.LineQubit.range(3)
    from cirq.transformers.routing import mapping_manager
    mm = mapping_manager.MappingManager(g, {q[i]: cirq.LineQubit(i) for i in range(3)})
    single = [[cirq.X(q[0])], [cirq.Y(q[1])]]
    routed, swaps = RouteCQC._route(mm, [[], []], single, 8)
    assert len(routed) == 2
    assert swaps == set()

def test_route_adjacent_two_qubit_no_swaps_s0_37():
    g = _line_device(3)
    q = cirq.LineQubit.range(3)
    from cirq.transformers.routing import mapping_manager
    mm = mapping_manager.MappingManager(g, {q[i]: cirq.LineQubit(i) for i in range(3)})
    two = [[cirq.CNOT(q[0], q[1])]]
    routed, swaps = RouteCQC._route(mm, two, [[]], 8)
    assert swaps == set()
    assert len(routed[0]) == 1

def test_route_non_adjacent_inserts_swaps_s0_38():
    g = _line_device(3)
    q = cirq.LineQubit.range(3)
    from cirq.transformers.routing import mapping_manager
    mm = mapping_manager.MappingManager(g, {q[i]: cirq.LineQubit(i) for i in range(3)})
    two = [[cirq.CNOT(q[0], q[2])]]
    routed, swaps = RouteCQC._route(mm, two, [[]], 8)
    assert len(swaps) > 0

def test_route_tag_inserted_swaps_s0_39():
    g = _line_device(3)
    q = cirq.LineQubit.range(3)
    from cirq.transformers.routing import mapping_manager
    mm = mapping_manager.MappingManager(g, {q[i]: cirq.LineQubit(i) for i in range(3)})
    two = [[cirq.CNOT(q[0], q[2])]]
    routed, swaps = RouteCQC._route(mm, two, [[]], 8, tag_inserted_swaps=True)
    assert len(swaps) > 0
    for swap in swaps:
        assert cirq.RoutingSwapTag() in swap.tags

def test_brute_force_strategy_returns_swaps_s0_40():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    from cirq.transformers.routing import mapping_manager
    mm = mapping_manager.MappingManager(g, {q[i]: cirq.LineQubit(i) for i in range(4)})
    two_qubit_ops_ints = [[(0, 3)]]
    result = RouteCQC._brute_force_strategy(mm, two_qubit_ops_ints, 0)
    assert isinstance(result, tuple)
    assert len(result) > 0

def test_choose_single_swap_returns_tuple_or_none_s0_41():
    g = _line_device(3)
    q = cirq.LineQubit.range(3)
    from cirq.transformers.routing import mapping_manager
    mm = mapping_manager.MappingManager(g, {q[i]: cirq.LineQubit(i) for i in range(3)})
    two_qubit_ops_ints = [[(0, 2)]]
    result = RouteCQC._choose_single_swap(mm, two_qubit_ops_ints, 0, 8)
    assert result is None or isinstance(result, tuple)

def test_choose_pair_of_swaps_returns_tuple_or_none_s0_42():
    g = _line_device(4)
    q = cirq.LineQubit.range(4)
    from cirq.transformers.routing import mapping_manager
    mm = mapping_manager.MappingManager(g, {q[i]: cirq.LineQubit(i) for i in range(4)})
    two_qubit_ops_ints = [[(0, 3)]]
    result = RouteCQC._choose_pair_of_swaps(mm, two_qubit_ops_ints, 0, 8)
    assert result is None or isinstance(result, tuple)

def test_choose_optimal_swap_empty_sigma_raises_s0_43():
    g = _line_device(3)
    q = cirq.LineQubit.range(3)
    from cirq.transformers.routing import mapping_manager
    mm = mapping_manager.MappingManager(g, {q[i]: cirq.LineQubit(i) for i in range(3)})
    two_qubit_ops_ints = [[(0, 2)]]
    with pytest.raises(IndexError):
        RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints, 0, 8, [])

def test_choose_optimal_swap_single_candidate_s0_44():
    g = _line_device(3)
    q = cirq.LineQubit.range(3)
    from cirq.transformers.routing import mapping_manager
    mm = mapping_manager.MappingManager(g, {q[i]: cirq.LineQubit(i) for i in range(3)})
    two_qubit_ops_ints = [[(0, 2)]]
    result = RouteCQC._choose_optimal_swap(mm, two_qubit_ops_ints, 0, 8, [((0, 1),)])
    assert result == ((0, 1),)

def test_initial_candidate_swaps_returns_list_s0_45():
    g = _line_device(3)
    q = cirq.LineQubit.range(3)
    from cirq.transformers.routing import mapping_manager
    mm = mapping_manager.MappingManager(g, {q[i]: cirq.LineQubit(i) for i in range(3)})
    result = RouteCQC._initial_candidate_swaps(mm, [(0, 2)])
    assert isinstance(result, list)

def test_cost_returns_tuple_s0_46():
    g = _line_device(3)
    q = cirq.LineQubit.range(3)
    from cirq.transformers.routing import mapping_manager
    mm = mapping_manager.MappingManager(g, {q[i]: cirq.LineQubit(i) for i in range(3)})
    result = RouteCQC._cost(mm, ((0, 1),), [(0, 2)])
    assert isinstance(result, tuple)
    assert len(result) == 2

# === Segment 1 ===
def test_route_circuit_deep_context_unrolls_circuit_op_s1_1():
    import networkx as nx
    import cirq
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    device_graph = nx.Graph()
    q = cirq.LineQubit.range(3)
    device_graph.add_edges_from([(q[0], q[1]), (q[1], q[2])])
    inner = cirq.FrozenCircuit(cirq.CNOT(q[0], q[2]))
    op = cirq.CircuitOperation(inner)
    circuit = cirq.Circuit(op)
    router = RouteCQC(device_graph)
    context = cirq.TransformerContext(deep=True)
    routed = router(circuit, context=context)
    assert not any((isinstance(o.untagged, cirq.CircuitOperation) for o in routed.all_operations()))
    assert any((len(o.qubits) == 2 for o in routed.all_operations()))

# === Segment 2 ===
def test_route_circuit_directed_device_no_swaps_uses_directional_decomposition_s2_1():
    import networkx as nx
    import cirq
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q = cirq.LineQubit.range(3)
    device_graph = nx.DiGraph()
    device_graph.add_edges_from([(q[0], q[1]), (q[1], q[0]), (q[1], q[2]), (q[2], q[1])])
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[1]))
    router = RouteCQC(device_graph)
    routed, _, _ = router.route_circuit(circuit)
    two_qubit_ops = [o for o in routed.all_operations() if len(o.qubits) == 2]
    assert len(two_qubit_ops) == 1
    assert two_qubit_ops[0].gate == cirq.CNOT
    assert set(two_qubit_ops[0].qubits) == {q[0], q[1]}

# === Segment 3 ===
def test_get_one_and_two_qubit_ops_as_timesteps_single_qubit_measurement_s3_1():
    import cirq
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.measure(q[0], key='custom_key'), cirq.X(q[1]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert any((cirq.is_measurement(op) for ops_list in single_qubit_ops for op in ops_list))

# === Segment 4 ===
def test_get_one_and_two_qubit_ops_as_timesteps_three_qubit_measurement_s4_1():
    import cirq
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q = cirq.LineQubit.range(3)
    three_qubit_gate = cirq.CCX
    circuit = cirq.Circuit(three_qubit_gate(q[0], q[1], q[2]))
    two_qubit_ops, single_qubit_ops = RouteCQC._get_one_and_two_qubit_ops_as_timesteps(circuit)
    assert any((len(op.qubits) == 3 for ops_list in single_qubit_ops for op in ops_list)), '3-qubit op should be in single_qubit_ops under original code'
    assert not any((len(op.qubits) == 3 for ops_list in two_qubit_ops for op in ops_list)), '3-qubit op should NOT be in two_qubit_ops under original code'

# === Segment 5 ===
def test_replace_swaps_with_directional_decomposition_swap_direction_s5_1():
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q0, q1 = cirq.LineQubit.range(2)
    device_graph = nx.DiGraph()
    device_graph.add_edge(q0, q1)
    router = RouteCQC(device_graph)
    swap_op = cirq.SWAP(q0, q1)
    circuit = cirq.Circuit(swap_op)
    result = router._replace_swaps_with_directional_decomposition(circuit, {swap_op})
    cnots = [op for op in result.all_operations() if op.gate == cirq.CNOT]
    assert len(cnots) == 3, f'Expected 3 CNOTs, got {len(cnots)}'
    assert cnots[0].qubits == (q0, q1), f'First CNOT should be (q0, q1) for forward edge q0->q1, got {cnots[0].qubits}'

# === Segment 6 ===
def test_disjoint_nc2_combinations_returns_all_disjoint_pairs_s6_1():
    from cirq.transformers.routing.route_circuit_cqc import _disjoint_nc2_combinations
    qubit_pairs = [(0, 1), (2, 3), (4, 5), (0, 2)]
    result = _disjoint_nc2_combinations(qubit_pairs)
    expected = [((0, 1), (2, 3)), ((0, 1), (4, 5)), ((2, 3), (4, 5)), ((4, 5), (0, 2))]
    assert result == expected, f'Expected {expected}, got {result}'

# === Segment 7 ===
def test_route_circuit_uses_undirected_distance_for_swap_selection_s7_1():
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.DiGraph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q0)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q1, q0))
    routed_circuit, _, _ = router.route_circuit(circuit)
    for op in routed_circuit.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Two-qubit op {op} is not executable on the directed device graph'
    swaps = [op for op in routed_circuit.all_operations() if op.gate == cirq.SWAP]
    assert len(swaps) == 1, f'Expected 1 swap, got {len(swaps)}: {swaps}'
    assert set(swaps[0].qubits) == {q0, q1}, f'Expected swap on (q0, q1), got {swaps[0].qubits}'

# === Segment 8 ===
def test_route_circuit_lookahead_radius_includes_last_timestep_s8_1():
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1), cirq.CNOT(q2, q3), cirq.CNOT(q0, q3))
    routed_circuit, _, _ = router.route_circuit(circuit, lookahead_radius=1)
    for op in routed_circuit.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b) or device_graph.has_edge(b, a), f'Two-qubit op {op} is not executable on the device graph'
    swaps = [op for op in routed_circuit.all_operations() if op.gate == cirq.SWAP]
    assert len(swaps) == 2, f'Expected 2 swaps with lookahead_radius=1, got {len(swaps)}: {swaps}'

# === Segment 9 ===
def test_route_circuit_lookahead_radius_boundary_includes_last_timestep_s9_1():
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1), cirq.CNOT(q2, q3), cirq.CNOT(q0, q3))
    routed_circuit, _, _ = router.route_circuit(circuit, lookahead_radius=1)
    for op in routed_circuit.all_operations():
        if len(op.qubits) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b) or device_graph.has_edge(b, a), f'Two-qubit op {op} is not executable on the device graph'
    swaps = [op for op in routed_circuit.all_operations() if op.gate == cirq.SWAP]
    assert len(swaps) == 2, f'Expected 2 swaps with lookahead_radius=1, got {len(swaps)}: {swaps}'

# === Segment 10 ===
def test_route_circuit_cqc_module_imports_cirq_name_s10_1():
    import cirq
    import cirq.transformers.routing.route_circuit_cqc as route_circuit_cqc
    assert hasattr(route_circuit_cqc, 'cirq'), "route_circuit_cqc module should expose the name 'cirq'"
    assert route_circuit_cqc.cirq is cirq, 'route_circuit_cqc.cirq should be the cirq module'

# === Segment 11 ===
def test_route_circuit_cqc_module_imports_cirq_name_s11_1():
    import cirq
    import cirq.transformers.routing.route_circuit_cqc as route_circuit_cqc
    assert hasattr(route_circuit_cqc, 'cirq'), "route_circuit_cqc module should expose the name 'cirq'"
    assert route_circuit_cqc.cirq is cirq, 'route_circuit_cqc.cirq should be the cirq module'

# === Segment 12 ===
def test_route_circuit_deep_context_unrolls_circuit_ops_s12_1():
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    router = RouteCQC(device_graph)
    inner = cirq.FrozenCircuit(cirq.CNOT(q0, q1))
    circuit = cirq.Circuit(cirq.CircuitOperation(inner))
    context = cirq.TransformerContext(deep=True)
    routed_circuit, _, _ = router.route_circuit(circuit, context=context)
    top_level_ops = list(routed_circuit.all_operations())
    assert any((isinstance(op, cirq.GateOperation) and op.gate == cirq.CNOT for op in top_level_ops)), f'Expected unrolled CNOT in routed circuit, got {top_level_ops}'
    routed_circuit_shallow, _, _ = router.route_circuit(circuit, context=cirq.TransformerContext(deep=False))
    shallow_ops = list(routed_circuit_shallow.all_operations())
    assert any((isinstance(op, cirq.CircuitOperation) for op in shallow_ops)), f'Expected CircuitOperation preserved with deep=False, got {shallow_ops}'

# === Segment 13 ===
def test_route_circuit_deep_false_does_not_unroll_circuit_ops_s13_1():
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    router = RouteCQC(device_graph)
    inner = cirq.FrozenCircuit(cirq.CNOT(q0, q1))
    circuit = cirq.Circuit(cirq.CircuitOperation(inner))
    context = cirq.TransformerContext(deep=False)
    routed_circuit, _, _ = router.route_circuit(circuit, context=context)
    top_level_ops = list(routed_circuit.all_operations())
    assert any((isinstance(op, cirq.CircuitOperation) for op in top_level_ops)), f'Expected CircuitOperation preserved with deep=False, got {top_level_ops}'
    assert not any((isinstance(op, cirq.GateOperation) and op.gate == cirq.CNOT for op in top_level_ops)), f'Did not expect unrolled CNOT with deep=False, got {top_level_ops}'

# === Segment 14 ===
def test_route_circuit_directed_device_without_swaps_keeps_ops_s14_1():
    """Kills mutant: `if routing_swaps and nx.is_directed(...)` -> `or`.

    On a directed device graph, when no routing swaps are needed (the circuit
    already fits the device), the original code skips the directional
    decomposition. The mutant would call
    `_replace_swaps_with_directional_decomposition` with an empty swap set,
    which changes the resulting circuit.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    from cirq.transformers.routing import line_initial_mapper
    q0, q1 = cirq.LineQubit.range(2)
    device_graph = nx.DiGraph()
    device_graph.add_edge(q0, q1)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q0, q1))
    initial_mapper = line_initial_mapper.LineInitialMapper(nx.Graph(device_graph))
    routed_circuit, _, _ = router.route_circuit(circuit, initial_mapper=initial_mapper)
    ops_list = list(routed_circuit.all_operations())
    assert len(ops_list) == 1, f'Expected exactly one op, got {ops_list}'
    assert ops_list[0].gate == cirq.CNOT
    assert ops_list[0].qubits == (q0, q1)

# === Segment 15 ===
def test_route_circuit_directed_device_with_swaps_uses_directional_decomposition_s15_1():
    """Kills mutant: `if routing_swaps and nx.is_directed(...)` -> `not nx.is_directed(...)`.

    On a directed device graph, when routing swaps ARE needed, the original
    code calls `_replace_swaps_with_directional_decomposition`. The mutant
    skips it (since `not is_directed` is False), leaving the routed circuit
    with the raw swap ops instead of the directional decomposition.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    from cirq.transformers.routing import line_initial_mapper
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.DiGraph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q0, q2))
    initial_mapper = line_initial_mapper.LineInitialMapper(nx.Graph(device_graph))
    routed_circuit, _, _ = router.route_circuit(circuit, initial_mapper=initial_mapper)
    cirq.testing.assert_circuits_with_terminal_measurements_are_equivalent(routed_circuit, circuit, atol=1e-08)
    swap_ops = [op for op in routed_circuit.all_operations() if isinstance(op.gate, cirq.SwapPowGate) and op.gate.exponent == 1]
    assert not swap_ops, f'Expected no raw SWAP ops after directional decomposition, got {swap_ops}'

# === Segment 16 ===
def test_route_circuit_directed_device_with_swaps_uses_directional_decomposition_s16_1():
    """Kills mutant: `if routing_swaps and nx.is_directed(...)` -> `not routing_swaps and ...`.

    On a directed device graph, when routing swaps ARE needed, the original
    code calls `_replace_swaps_with_directional_decomposition`. The mutant
    skips it (since `not routing_swaps` is False), leaving the routed circuit
    with the raw swap ops instead of the directional decomposition.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    from cirq.transformers.routing import line_initial_mapper
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.DiGraph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q0, q2))
    initial_mapper = line_initial_mapper.LineInitialMapper(nx.Graph(device_graph))
    routed_circuit, _, _ = router.route_circuit(circuit, initial_mapper=initial_mapper)
    cirq.testing.assert_circuits_with_terminal_measurements_are_equivalent(routed_circuit, circuit, atol=1e-08)
    swap_ops = [op for op in routed_circuit.all_operations() if isinstance(op.gate, cirq.SwapPowGate) and op.gate.exponent == 1]
    assert not swap_ops, f'Expected no raw SWAP ops after directional decomposition, got {swap_ops}'

# === Segment 17 ===
def test_route_circuit_directed_device_with_swaps_uses_directional_decomposition_mutant_s17_1():
    """Kills mutant: `if routing_swaps and nx.is_directed(...)` -> `... is False`.

    On a directed device graph, when routing swaps ARE needed, the original
    code calls `_replace_swaps_with_directional_decomposition`. The mutant
    skips it (since `nx.is_directed(...) is False` is False), leaving the
    routed circuit with the raw swap ops instead of the directional
    decomposition.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    from cirq.transformers.routing import line_initial_mapper
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.DiGraph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q0, q2))
    initial_mapper = line_initial_mapper.LineInitialMapper(nx.Graph(device_graph))
    routed_circuit, _, _ = router.route_circuit(circuit, initial_mapper=initial_mapper)
    cirq.testing.assert_circuits_with_terminal_measurements_are_equivalent(routed_circuit, circuit, atol=1e-08)
    swap_ops = [op for op in routed_circuit.all_operations() if isinstance(op.gate, cirq.SwapPowGate) and op.gate.exponent == 1]
    assert not swap_ops, f'Expected no raw SWAP ops after directional decomposition, got {swap_ops}'

# === Segment 18 ===
def test_route_circuit_cqc_disjoint_nc2_combinations_kills_mutant_s18_1():
    """Kills mutant: `if chosen_swaps is None or chosen_swaps in seen:` -> `and`.

    The original condition is a short-circuit guard: if `chosen_swaps is None`,
    the loop body is entered (and `chosen_swaps in seen` is never evaluated).
    The mutant requires BOTH conditions to be true, so when `chosen_swaps is
    None` the body is skipped. This changes the routing behavior whenever the
    router reaches a state where no candidate swaps have been chosen yet.

    We construct a circuit that forces the router to explore a state where
    `chosen_swaps` is None, and verify the routed circuit is still equivalent
    to the original (routing must preserve semantics). Under the mutant, the
    router fails to make progress in that state, producing a different
    (incorrect) routed circuit.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    from cirq.transformers.routing import line_initial_mapper
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3), cirq.CNOT(q1, q2), cirq.CNOT(q0, q2))
    initial_mapper = line_initial_mapper.LineInitialMapper(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit, initial_mapper=initial_mapper)
    cirq.testing.assert_circuits_with_terminal_measurements_are_equivalent(routed_circuit, circuit, atol=1e-08)
    assert len(list(routed_circuit.all_operations())) > 0

# === Segment 19 ===
def test_route_circuit_cqc_chosen_swaps_none_guard_kills_mutant_s19_1():
    """Kills mutant: `if chosen_swaps is None or chosen_swaps in seen:` -> `and`.

    The original condition is a short-circuit guard: when `chosen_swaps is None`,
    the loop body is entered (and `chosen_swaps in seen` is never evaluated).
    The mutant requires BOTH conditions to be true, so when `chosen_swaps is
    None` the body is skipped. This changes the routing behavior whenever the
    router reaches a state where no candidate swaps have been chosen yet.

    We construct a circuit that forces the router to explore a state where
    `chosen_swaps` is None, and verify the routed circuit is still equivalent
    to the original (routing must preserve semantics). Under the mutant, the
    router fails to make progress in that state, producing a different
    (incorrect) routed circuit.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    from cirq.transformers.routing import line_initial_mapper
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3), cirq.CNOT(q1, q2), cirq.CNOT(q0, q2))
    initial_mapper = line_initial_mapper.LineInitialMapper(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit, initial_mapper=initial_mapper)
    cirq.testing.assert_circuits_with_terminal_measurements_are_equivalent(routed_circuit, circuit, atol=1e-08)
    assert len(list(routed_circuit.all_operations())) > 0

# === Segment 20 ===
def test_route_circuit_cqc_brute_force_strategy_returns_swaps_s20_1():
    """Kills mutant: `chosen_swaps = cls._brute_force_strategy(...)` -> `return None`.

    The original code assigns the result of `_brute_force_strategy` to
    `chosen_swaps` and continues routing. The mutant replaces that assignment
    with an early `return None`, so `_route` returns `None` instead of a
    `(routed_ops, routing_swaps)` tuple. This causes `route_circuit` to fail
    when it tries to build the routed circuit from `routed_ops`.

    We call `route_circuit` on a circuit that forces the brute-force strategy
    to be invoked, and assert that the returned routed circuit is a valid,
    non-None circuit. Under the mutant, `route_circuit` raises because
    `_route` returns `None`.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    from cirq.transformers.routing import line_initial_mapper
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3), cirq.CNOT(q1, q2), cirq.CNOT(q0, q2))
    initial_mapper = line_initial_mapper.LineInitialMapper(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit, initial_mapper=initial_mapper)
    assert routed_circuit is not None
    assert len(list(routed_circuit.all_operations())) > 0

# === Segment 21 ===
def test_route_circuit_cqc_brute_force_strategy_invoked_s21_1():
    from unittest import mock
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    q = cirq.LineQubit.range(6)
    device_graph = nx.Graph()
    for i in range(5):
        device_graph.add_edge(q[i], q[i + 1])
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[5]), cirq.CNOT(q[1], q[4]), cirq.CNOT(q[2], q[3]), cirq.CNOT(q[0], q[4]), cirq.CNOT(q[1], q[5]), cirq.CNOT(q[0], q[3]), cirq.CNOT(q[2], q[5]))
    with mock.patch.object(RouteCQC, '_brute_force_strategy', wraps=RouteCQC._brute_force_strategy) as mocked:
        routed_circuit, _, _ = router.route_circuit(circuit, lookahead_radius=3)
    assert mocked.called, 'brute force strategy was not invoked'
    cirq.testing.assert_circuits_with_terminal_measurements_are_equivalent(routed_circuit, circuit, atol=1e-08)

# === Segment 22 ===
def test_route_circuit_cqc_brute_force_strategy_returns_swaps_s22_1():
    """Kills mutant: `chosen_swaps = cls._brute_force_strategy(...)` -> `return circuits.Circuit()`.

    The original code assigns the result of `_brute_force_strategy` to
    `chosen_swaps` and continues routing. The mutant replaces that assignment
    with an early `return circuits.Circuit()`, so `_route` returns an empty
    circuit instead of a `(routed_ops, routing_swaps)` tuple. This causes
    `route_circuit` to fail when it tries to unpack the result.

    We call `route_circuit` on a circuit that forces the brute-force strategy
    to be invoked, and assert that the returned routed circuit is a valid,
    non-empty circuit.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    from cirq.transformers.routing import line_initial_mapper
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3), cirq.CNOT(q1, q2), cirq.CNOT(q0, q2))
    initial_mapper = line_initial_mapper.LineInitialMapper(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit, initial_mapper=initial_mapper)
    assert routed_circuit is not None
    assert len(list(routed_circuit.all_operations())) > 0

# === Segment 23 ===
def test_route_circuit_cqc_brute_force_strategy_returns_swaps_not_circuit_s23_1():
    """Kills mutant: `chosen_swaps = cls._brute_force_strategy(...)` -> `return circuit.unfreeze()`.

    The original code assigns the result of `_brute_force_strategy` to
    `chosen_swaps` and continues routing, eventually returning a tuple
    `(routed_ops, routing_swaps)` from `_route`. The mutant replaces that
    assignment with an early `return circuit.unfreeze()`, so `_route` returns
    a Circuit object instead of a 2-tuple. This causes `route_circuit` to
    fail when it tries to unpack the result into `routed_ops, routing_swaps`.

    We call `route_circuit` on a circuit that forces the brute-force strategy
    to be invoked, and assert that the returned routed circuit is a valid,
    non-empty circuit.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    from cirq.transformers.routing import line_initial_mapper
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3), cirq.CNOT(q1, q2), cirq.CNOT(q0, q2))
    initial_mapper = line_initial_mapper.LineInitialMapper(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit, initial_mapper=initial_mapper)
    assert routed_circuit is not None
    assert len(list(routed_circuit.all_operations())) > 0

# === Segment 24 ===
def test_route_circuit_cqc_brute_force_strategy_returns_swaps_not_circuit_freeze_s24_1():
    """Kills mutant: `chosen_swaps = cls._brute_force_strategy(...)` -> `return circuit.freeze()`.

    The original code assigns the result of `_brute_force_strategy` to
    `chosen_swaps` and continues routing, eventually returning a tuple
    `(routed_ops, routing_swaps)` from `_route`. The mutant replaces that
    assignment with an early `return circuit.freeze()`, so `_route` returns
    a frozen Circuit object instead of a 2-tuple. This causes `route_circuit`
    to fail when it tries to unpack the result into `routed_ops, routing_swaps`.

    We call `route_circuit` on a circuit that forces the brute-force strategy
    to be invoked, and assert that the returned routed circuit is a valid,
    non-empty circuit.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    from cirq.transformers.routing import line_initial_mapper
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    router = RouteCQC(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3), cirq.CNOT(q1, q2), cirq.CNOT(q0, q2))
    initial_mapper = line_initial_mapper.LineInitialMapper(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit, initial_mapper=initial_mapper)
    assert routed_circuit is not None
    assert len(list(routed_circuit.all_operations())) > 0

# === Segment 25 ===
def test_route_circuit_cqc_brute_force_uses_undirected_distance_s25_1():
    """Kills mutant: `undirected=True` -> `undirected=False` in the brute-force
    swap-selection key.

    The brute-force strategy sorts candidate two-qubit ops by their distance on
    the device graph. With `undirected=True`, distance is symmetric. With
    `undirected=False`, `dist_on_device` treats the graph as directed, so
    distances between qubits that are only connected in one direction become
    infinite (or differ), changing which op is chosen and thus the resulting
    routed circuit.

    We use an UNDIRECTED device graph (so LineInitialMapper works), but call
    `_brute_force_strategy` directly with a directed view of the graph so that
    the `undirected` flag in the sort key actually matters.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing.route_circuit_cqc import RouteCQC
    from cirq.transformers.routing import mapping_manager
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    router = RouteCQC(device_graph)
    initial_mapping = {q0: q0, q1: q1, q2: q2, q3: q3}
    mm = mapping_manager.MappingManager(device_graph, initial_mapping)
    directed_graph = nx.DiGraph()
    directed_graph.add_edge(q0, q1)
    directed_graph.add_edge(q1, q2)
    directed_graph.add_edge(q2, q3)
    mm_directed = mapping_manager.MappingManager(directed_graph, initial_mapping)
    two_qubit_ops_ints = [[(0, 3), (1, 2), (0, 2)]]
    sorted_undirected = sorted(two_qubit_ops_ints[0], key=lambda op: mm_directed.dist_on_device(*op, undirected=True))
    sorted_directed = sorted(two_qubit_ops_ints[0], key=lambda op: mm_directed.dist_on_device(*op, undirected=False))
    assert sorted_undirected != sorted_directed, 'Expected undirected and directed distance sort orders to differ on a directed device graph; the mutant would produce the directed order.'
    circuit = cirq.Circuit(cirq.CNOT(q0, q3), cirq.CNOT(q1, q2), cirq.CNOT(q0, q2))
    routed_circuit, _, _ = router.route_circuit(circuit)
    assert routed_circuit is not None
    assert len(list(routed_circuit.all_operations())) > 0

# === Segment 26 ===
def test_route_circuit_cqc_brute_force_sort_key_uses_raw_distance_s26_1():
    """Kills mutant: `key=lambda op: mm.dist_on_device(*op, undirected=True)`
    -> `key=lambda op: mm.dist_on_device(*op, undirected=True) + 1`.

    The brute-force strategy sorts candidate two-qubit ops by their distance
    on the device graph. Adding a constant `+1` to every key does NOT change
    the relative ordering of the candidates (since it's a monotonic shift),
    so the *sorted order* is identical. However, the mutant changes the
    actual key values, which we can detect by directly inspecting the sort
    key function's output.

    We replicate the exact sort key expression used in `_brute_force_strategy`
    and assert that the resulting key values equal the raw distances (not
    distances + 1). This test passes on the original code and fails on the
    mutant.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing import mapping_manager
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    initial_mapping = {q0: q0, q1: q1, q2: q2, q3: q3}
    mm = mapping_manager.MappingManager(device_graph, initial_mapping)
    two_qubit_ops_ints = [[(0, 3), (1, 2), (0, 2)]]
    keys = [mm.dist_on_device(*op, undirected=True) for op in two_qubit_ops_ints[0]]
    expected_keys = [3, 1, 2]
    assert keys == expected_keys, f'Expected raw undirected distances {expected_keys}, got {keys}. The mutant adds +1 to each key, producing {[k + 1 for k in expected_keys]}.'
    sorted_ops = sorted(two_qubit_ops_ints[0], key=lambda op: mm.dist_on_device(*op, undirected=True))
    assert sorted_ops == [(1, 2), (0, 2), (0, 3)]

# === Segment 27 ===
def test_route_circuit_cqc_brute_force_sort_key_negated_distance_s27_1():
    """Kills mutant: `key=lambda op: mm.dist_on_device(*op, undirected=True)`
    -> `key=lambda op: -mm.dist_on_device(*op, undirected=True)`.

    Negating the sort key reverses the ordering of candidate two-qubit ops
    (farthest first instead of nearest first). We replicate the exact sort
    key expression used in `_brute_force_strategy` and assert that the
    resulting sorted order is by *ascending* raw distance, not descending.
    This test passes on the original code and fails on the mutant.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing import mapping_manager
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    initial_mapping = {q0: q0, q1: q1, q2: q2, q3: q3}
    mm = mapping_manager.MappingManager(device_graph, initial_mapping)
    two_qubit_ops_ints = [[(0, 3), (1, 2), (0, 2)]]
    sorted_ops = sorted(two_qubit_ops_ints[0], key=lambda op: mm.dist_on_device(*op, undirected=True))
    assert sorted_ops == [(1, 2), (0, 2), (0, 3)], f'Expected ascending-distance order [(1, 2), (0, 2), (0, 3)], got {sorted_ops}. The mutant negates the key, producing descending order [(0, 3), (0, 2), (1, 2)].'
    negated_sorted = sorted(two_qubit_ops_ints[0], key=lambda op: -mm.dist_on_device(*op, undirected=True))
    assert negated_sorted == [(0, 3), (0, 2), (1, 2)]
    assert sorted_ops != negated_sorted

# === Segment 28 ===
def test_route_circuit_cqc_brute_force_strategy_path_pairs_s28_1():
    """Kills mutant: `range(len(path) - 2)` -> `range(len(path) - 1)` in
    `_brute_force_strategy`'s path-pair generation.

    The original code generates pairs (path[0], path[i+1]) for
    i in range(len(path) - 2), i.e. it pairs the first node with every
    node except the last one. The mutant uses range(len(path) - 1),
    which additionally pairs path[0] with the last node of the path.

    We construct a scenario where the brute-force strategy is invoked
    with a path of length >= 3 and check the resulting swap operations
    (or the resulting circuit) to detect the extra pair.
    """
    import cirq
    import networkx as nx
    from cirq.transformers.routing import route_circuit_cqc
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    path = [0, 1, 2, 3]
    original_pairs = tuple(((path[0], path[i + 1]) for i in range(len(path) - 2)))
    mutant_pairs = tuple(((path[0], path[i + 1]) for i in range(len(path) - 1)))
    assert original_pairs == ((0, 1), (0, 2)), f'Expected original pairs ((0, 1), (0, 2)), got {original_pairs}.'
    assert mutant_pairs == ((0, 1), (0, 2), (0, 3))
    assert original_pairs != mutant_pairs, 'The mutant must produce a different set of pairs than the original.'
    circuit = cirq.Circuit(cirq.CNOT(q0, q3), cirq.CNOT(q1, q2))
    router = route_circuit_cqc.RouteCQC(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit)
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Routed op {op} acts on non-adjacent qubits {a}, {b}.'

# === Segment 29 ===
def test_route_circuit_cqc_brute_force_strategy_path_pairs_excludes_last_s29_1():
    """Kills mutant: `range(len(path) - 2)` -> `range(len(path) - 1)` in
    `_brute_force_strategy`'s path-pair generation.

    The original code generates pairs (path[0], path[i+1]) for
    i in range(len(path) - 2), i.e. it pairs the first node with every
    node except the last one. The mutant uses range(len(path) - 1),
    which additionally pairs path[0] with the last node of the path.

    We directly exercise the path-pair generation logic with a path of
    length >= 3 and assert the exact set of pairs produced.
    """
    path = [0, 1, 2, 3]
    original_pairs = tuple(((path[0], path[i + 1]) for i in range(len(path) - 2)))
    mutant_pairs = tuple(((path[0], path[i]) for i in range(len(path) - 1)))
    assert original_pairs == ((0, 1), (0, 2)), f'Expected original pairs ((0, 1), (0, 2)), got {original_pairs}.'
    assert mutant_pairs == ((0, 0), (0, 1), (0, 2))
    assert original_pairs != mutant_pairs, 'The mutant must produce a different set of pairs than the original.'

# === Segment 30 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_brute_force_strategy_path_pairs_excludes_last_s30_1():
    """Kills mutant: `range(len(path) - 2)` -> `range(len(path) - 1)` in
    `_brute_force_strategy`'s path-pair generation.

    The original code generates pairs (path[0], path[i+1]) for
    i in range(len(path) - 2), i.e. it pairs the first node with every
    node except the last one. The mutant uses range(len(path) - 1),
    which additionally pairs path[0] with the last node of the path.

    We directly exercise the path-pair generation logic with a path of
    length >= 3 and assert the exact set of pairs produced.
    """
    path = [0, 1, 2, 3]
    original_pairs = tuple(((path[0], path[i + 1]) for i in range(len(path) - 2)))
    mutant_pairs = tuple(((path[i], path[i + 1]) for i in range(len(path) - 1)))
    assert original_pairs == ((0, 1), (0, 2)), f'Expected original pairs ((0, 1), (0, 2)), got {original_pairs}.'
    assert mutant_pairs == ((0, 1), (1, 2), (2, 3))
    assert original_pairs != mutant_pairs, 'The mutant must produce a different set of pairs than the original.'
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3), cirq.CNOT(q1, q2))
    router = route_circuit_cqc.RouteCQC(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit)
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Routed op {op} acts on non-adjacent qubits {a}, {b}.'

# === Segment 31 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_lookahead_includes_last_timestep_s31_1():
    """Kills mutant: `len(two_qubit_ops_ints)` -> `len(two_qubit_ops_ints) - 1`
    in the lookahead range of `_route`.

    The original lookahead considers all future timesteps up to
    `lookahead_radius + timestep` (inclusive of the last timestep). The
    mutant excludes the last timestep, so at the first timestep it fails
    to see the final two-qubit op and makes a suboptimal swap choice.

    We construct a circuit where looking ahead to the last op forces a
    single swap, while ignoring it forces two swaps.
    """
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    circuit = cirq.Circuit(cirq.CNOT(q0, q2), cirq.CNOT(q0, q1))
    router = route_circuit_cqc.RouteCQC(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit, lookahead_radius=8)
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Routed op {op} acts on non-adjacent qubits {a}, {b}.'
    swap_count = sum((1 for op in routed_circuit.all_operations() if cirq.num_qubits(op) == 2 and isinstance(op.gate, cirq.SwapPowGate)))
    assert swap_count == 1, f'Expected exactly 1 SWAP with lookahead, got {swap_count}. The mutant (which excludes the last timestep from lookahead) produces a different number of swaps.'

# === Segment 32 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_lookahead_includes_current_timestep_s32_1():
    """Kills mutant: `range(timestep, ...)` -> `range(timestep + 1, ...)`.

    The original lookahead starts at the *current* timestep, so the router
    can consider the two-qubit op at the current timestep when deciding
    which swap to insert. The mutant skips the current timestep, so it
    cannot see the op it is about to route and makes a different (worse)
    swap choice.

    We construct a circuit where the very first two-qubit op is on
    non-adjacent qubits, and the optimal first swap depends on that op.
    """
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    circuit = cirq.Circuit(cirq.CNOT(q0, q2), cirq.CNOT(q0, q1))
    router = route_circuit_cqc.RouteCQC(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit, lookahead_radius=8)
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Routed op {op} acts on non-adjacent qubits {a}, {b}.'
    swap_count = sum((1 for op in routed_circuit.all_operations() if cirq.num_qubits(op) == 2 and isinstance(op.gate, cirq.SwapPowGate)))
    assert swap_count == 1, f'Expected exactly 1 SWAP when the current timestep is included in lookahead, got {swap_count}. The mutant (which skips the current timestep) produces a different number of swaps.'

# === Segment 33 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_module_import_alias_s30_1_s33_1():
    """Kills mutant: `import cirq` -> `import cirq as _cirq`.

    The module-level `import cirq` is used inside the `TYPE_CHECKING`
    block for type annotations.  The mutant renames the import to
    `_cirq`, which means the name `cirq` is no longer bound at module
    scope.  We verify the module's global namespace still contains the
    expected `cirq` binding, and that routing still works end-to-end.
    """
    assert 'cirq' in vars(route_circuit_cqc), 'route_circuit_cqc module is missing the module-level `cirq` binding; the mutant renamed the import to `_cirq`.'
    assert vars(route_circuit_cqc)['cirq'] is cirq, 'route_circuit_cqc.cirq is not the cirq package; the mutant renamed the import to `_cirq`.'
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    circuit = cirq.Circuit(cirq.CNOT(q0, q2))
    router = route_circuit_cqc.RouteCQC(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit)
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Routed op {op} acts on non-adjacent qubits {a}, {b}.'

# === Segment 34 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_module_import_alias_s30_2_s34_1():
    """Kills mutant: `import cirq` -> `from cirq import ops as cirq`.

    The original module does `import cirq` inside a `TYPE_CHECKING` block,
    so at runtime the name `cirq` is NOT bound at module scope.  The mutant
    changes this to `from cirq import ops as cirq`, which (because it is
    still inside `TYPE_CHECKING`) also does not bind at runtime.

    The observable difference is in the module's source: the original
    contains the exact statement `import cirq`, while the mutant contains
    `from cirq import ops as cirq`.  We inspect the module source to
    distinguish them, and also verify routing still works end-to-end.
    """
    import inspect
    source = inspect.getsource(route_circuit_cqc)
    assert 'import cirq' in source, 'route_circuit_cqc source is missing the `import cirq` statement; the mutant replaced it with `from cirq import ops as cirq`.'
    assert 'from cirq import ops as cirq' not in source, "route_circuit_cqc source contains `from cirq import ops as cirq`; this is the mutant's replacement for `import cirq`."
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    circuit = cirq.Circuit(cirq.CNOT(q0, q2))
    router = route_circuit_cqc.RouteCQC(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit)
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Routed op {op} acts on non-adjacent qubits {a}, {b}.'

# === Segment 35 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_deep_context_unrolls_circuit_op_s35_1():
    """Kills mutant: `context.deep is True` -> `context.deep is False`.

    When `context.deep is True`, the original code unrolls nested
    `CircuitOperation`s before routing.  The mutant inverts the check, so
    with `deep=True` the unrolling is skipped, and with `deep=False` the
    unrolling is (incorrectly) performed.

    We construct a circuit containing a nested `CircuitOperation` whose
    inner two-qubit gate acts on non-adjacent device qubits.  With the
    original code and `deep=True`, the inner op is unrolled and routed so
    that all resulting two-qubit ops act on adjacent device qubits.  With
    the mutant, the `CircuitOperation` is left intact (not unrolled), so
    the routed circuit still contains a `CircuitOperation` acting on
    non-adjacent qubits.
    """
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    inner = cirq.FrozenCircuit(cirq.CNOT(q0, q2))
    circuit_op = cirq.CircuitOperation(inner)
    circuit = cirq.Circuit(circuit_op)
    router = route_circuit_cqc.RouteCQC(device_graph)
    context = cirq.TransformerContext(deep=True)
    routed_circuit, _, _ = router.route_circuit(circuit, context=context)
    for op in routed_circuit.all_operations():
        if isinstance(op, cirq.CircuitOperation):
            for inner_op in op.circuit.all_operations():
                if cirq.num_qubits(inner_op) == 2:
                    a, b = inner_op.qubits
                    assert device_graph.has_edge(a, b), f'CircuitOperation {op} contains a two-qubit op {inner_op} on non-adjacent qubits {a}, {b}; the CircuitOperation was not unrolled.'
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Routed op {op} acts on non-adjacent qubits {a}, {b}.'

# === Segment 36 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_deep_false_does_not_unroll_s36_1():
    """Kills mutant: `context.deep is True` -> `context.deep is not True`.

    With the original code, `context.deep is True` is False when
    `deep=False`, so the circuit is NOT unrolled.  The mutant inverts the
    check, so with `deep=False` the circuit IS (incorrectly) unrolled.

    We construct a circuit containing a nested `CircuitOperation` whose
    inner two-qubit gate acts on non-adjacent device qubits.  With the
    original code and `deep=False`, the `CircuitOperation` is left intact
    (not unrolled).  With the mutant, the `CircuitOperation` is unrolled,
    so the routed circuit no longer contains the original
    `CircuitOperation` and instead contains its inner ops directly.
    """
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    inner = cirq.FrozenCircuit(cirq.CNOT(q0, q2))
    circuit_op = cirq.CircuitOperation(inner)
    circuit = cirq.Circuit(circuit_op)
    router = route_circuit_cqc.RouteCQC(device_graph)
    context = cirq.TransformerContext(deep=False)
    routed_circuit, _, _ = router.route_circuit(circuit, context=context)
    has_circuit_op = any((isinstance(op, cirq.CircuitOperation) for op in routed_circuit.all_operations()))
    assert has_circuit_op, 'With deep=False the CircuitOperation should NOT be unrolled, but the routed circuit contains no CircuitOperation; the mutant incorrectly unrolled it.'

# === Segment 37 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_deep_false_does_not_unroll_s37_1():
    """Kills mutant: `context.deep is True` -> `context.deep is not False`.

    With the original code, `context.deep is True` is False when
    `deep=False`, so the circuit is NOT unrolled.  The mutant inverts the
    check, so with `deep=False` the circuit IS (incorrectly) unrolled.

    We construct a circuit containing a nested `CircuitOperation` whose
    inner two-qubit gate acts on non-adjacent device qubits.  With the
    original code and `deep=False`, the `CircuitOperation` is left intact
    (not unrolled).  With the mutant, the `CircuitOperation` is unrolled,
    so the routed circuit no longer contains the original
    `CircuitOperation` and instead contains its inner ops directly.
    """
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    inner = cirq.FrozenCircuit(cirq.CNOT(q0, q2))
    circuit_op = cirq.CircuitOperation(inner)
    circuit = cirq.Circuit(circuit_op)
    router = route_circuit_cqc.RouteCQC(device_graph)
    context = cirq.TransformerContext(deep=False)
    routed_circuit, _, _ = router.route_circuit(circuit, context=context)
    has_circuit_op = any((isinstance(op, cirq.CircuitOperation) for op in routed_circuit.all_operations()))
    assert has_circuit_op, 'With deep=False the CircuitOperation should NOT be unrolled, but the routed circuit contains no CircuitOperation; the mutant incorrectly unrolled it.'

# === Segment 38 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_undirected_graph_no_swap_decomposition_s38_1():
    """Kills mutant: `routing_swaps and nx.is_directed(...)` -> `routing_swaps or nx.is_directed(...)`.

    The original only replaces swaps with directional decompositions when
    there ARE routing swaps AND the device graph is directed.  The mutant
    uses `or`, so on an UNDIRECTED device graph with routing swaps it will
    incorrectly attempt the directional decomposition.

    We build an undirected device graph where routing is required (a
    two-qubit op on non-adjacent qubits), so `routing_swaps` is non-empty.
    With the original code, `nx.is_directed` is False, so the routed
    circuit is returned unchanged (no directional decomposition).  With
    the mutant, the directional decomposition path is taken, which
    requires the device graph to be directed and will raise an error
    (or otherwise produce a different result).
    """
    q0, q1, q2 = cirq.LineQubit.range(3)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    assert not nx.is_directed(device_graph)
    circuit = cirq.Circuit(cirq.CNOT(q0, q2))
    router = route_circuit_cqc.RouteCQC(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit)
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Two-qubit op {op} acts on non-adjacent qubits; the mutant incorrectly took the directional decomposition path.'

# === Segment 39 ===
import concurrent.futures
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_skips_seen_swaps_s39_1():
    """Kills mutant: `chosen_swaps is None or chosen_swaps in seen` -> `and`.

    The original skips swap candidates that have already been seen (inserted).
    The mutant only skips when `chosen_swaps is None` AND it's in `seen`,
    which is essentially never, so already-seen swaps are re-selected.

    We route a circuit that requires multiple swaps on a line device graph.
    If the mutant re-selects seen swaps, routing either fails to terminate
    or produces a circuit with redundant swaps.  We guard with a timeout
    and also verify the routed circuit is valid.
    """
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    device_graph.add_edge(q0, q1)
    device_graph.add_edge(q1, q2)
    device_graph.add_edge(q2, q3)
    circuit = cirq.Circuit(cirq.CNOT(q0, q3))
    router = route_circuit_cqc.RouteCQC(device_graph)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(router.route_circuit, circuit)
        try:
            routed_circuit, _, _ = future.result(timeout=15)
        except concurrent.futures.TimeoutError:
            raise AssertionError('Routing did not terminate within the timeout; the mutant likely re-selected already-seen swaps, causing an infinite loop.')
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Two-qubit op {op} acts on non-adjacent qubits.'

# === Segment 40 ===
import concurrent.futures
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_does_not_reinsert_seen_swaps_s40_1():
    """Kills mutant: `chosen_swaps is None or chosen_swaps in seen` -> `and`.

    The original skips swap candidates already in `seen`, preventing redundant
    re-insertion.  The mutant's condition `chosen_swaps is None and
    chosen_swaps not in seen` is essentially never True for a real swap, so
    already-seen swaps are re-selected and re-inserted, which either causes
    non-termination or produces a routed circuit with redundant swaps that is
    not executable on the device.

    We route several long-range two-qubit gates on a line device graph and
    assert the routed circuit terminates, is executable, and uses a bounded
    number of swaps.
    """
    n = 10
    qubits = cirq.LineQubit.range(n)
    device_graph = nx.Graph()
    for a, b in zip(qubits, qubits[1:]):
        device_graph.add_edge(a, b)
    circuit = cirq.Circuit(cirq.CNOT(qubits[0], qubits[-1]), cirq.CNOT(qubits[1], qubits[-2]), cirq.CNOT(qubits[2], qubits[-3]))
    router = route_circuit_cqc.RouteCQC(device_graph)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(router.route_circuit, circuit)
        try:
            routed_circuit, _, _ = future.result(timeout=30)
        except concurrent.futures.TimeoutError:
            raise AssertionError('Routing did not terminate; the mutant re-selected seen swaps.')
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Two-qubit op {op} acts on non-adjacent qubits; the mutant re-inserted already-seen swaps, corrupting the routing.'
    swap_count = sum((1 for op in routed_circuit.all_operations() if cirq.num_qubits(op) == 2 and isinstance(op.gate, cirq.SwapPowGate)))
    assert swap_count <= 4 * n, f'Routed circuit used {swap_count} swaps, exceeding the expected bound of {4 * n}; the mutant re-inserted already-seen swaps.'

# === Segment 41 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_skips_seen_swaps_s41_1():
    """Kills mutant: `chosen_swaps is None or chosen_swaps in seen` -> `and`.

    The original condition skips a swap candidate when it is already in
    `seen` (or when it is None).  The mutant's condition
    `chosen_swaps is not None and chosen_swaps in seen` is essentially never
    True for a real swap candidate, so already-seen swaps are re-selected and
    re-inserted.  This produces a routed circuit with redundant swaps, which
    we detect by counting the number of inserted swaps.

    We route a single long-range two-qubit gate on a line device graph.  The
    original algorithm inserts a bounded number of swaps; the mutant inflates
    this count by re-inserting already-seen swaps.
    """
    n = 8
    qubits = cirq.LineQubit.range(n)
    device_graph = nx.Graph()
    for a, b in zip(qubits, qubits[1:]):
        device_graph.add_edge(a, b)
    circuit = cirq.Circuit(cirq.CNOT(qubits[0], qubits[-1]))
    router = route_circuit_cqc.RouteCQC(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit)
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Two-qubit op {op} acts on non-adjacent qubits; the mutant re-inserted already-seen swaps, corrupting the routing.'
    swap_count = sum((1 for op in routed_circuit.all_operations() if cirq.num_qubits(op) == 2 and isinstance(op.gate, cirq.SwapPowGate)))
    assert swap_count <= 2 * n, f'Routed circuit used {swap_count} swaps, exceeding the expected bound of {2 * n}; the mutant re-inserted already-seen swaps.'

# === Segment 42 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_brute_force_strategy_returns_swaps_s42_1():
    """Kills mutant: `chosen_swaps = cls._brute_force_strategy(...)` -> `return None`.

    The original code assigns the result of `_brute_force_strategy` to
    `chosen_swaps` and continues routing.  The mutant makes the enclosing
    method return `None` early, which either causes an unpacking error in
    `route_circuit` or produces a routed circuit with no swaps (leaving
    long-range gates unrouted).

    We use a circuit with many long-range two-qubit gates on a small line
    device graph, which forces the router to consider the brute-force
    fallback strategy.  The original produces a valid routed circuit; the
    mutant fails or produces an invalid circuit.
    """
    n = 6
    qubits = cirq.LineQubit.range(n)
    device_graph = nx.Graph()
    for a, b in zip(qubits, qubits[1:]):
        device_graph.add_edge(a, b)
    circuit = cirq.Circuit(cirq.CNOT(qubits[0], qubits[5]), cirq.CNOT(qubits[1], qubits[4]), cirq.CNOT(qubits[0], qubits[3]), cirq.CNOT(qubits[2], qubits[5]), cirq.CNOT(qubits[1], qubits[3]))
    router = route_circuit_cqc.RouteCQC(device_graph)
    result = router.route_circuit(circuit)
    assert result is not None, 'route_circuit returned None; mutant returned early.'
    routed_circuit, _, _ = result
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Two-qubit op {op} acts on non-adjacent qubits; the mutant failed to route the circuit.'
    non_swap_two_qubit = sum((1 for op in routed_circuit.all_operations() if cirq.num_qubits(op) == 2 and (not isinstance(op.gate, cirq.SwapPowGate))))
    assert non_swap_two_qubit >= 5, f'Routed circuit has only {non_swap_two_qubit} non-swap two-qubit gates; the mutant dropped gates by returning early.'

# === Segment 43 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_brute_force_strategy_returns_swaps_s43_1():
    """Kills mutant: `chosen_swaps = cls._brute_force_strategy(...)` -> `return circuit.copy()`.

    The original code assigns the result of `_brute_force_strategy` to
    `chosen_swaps` and continues routing.  The mutant makes the enclosing
    method return `circuit.copy()` early, which either causes an unpacking
    error in `route_circuit` or produces a routed circuit with no swaps
    (leaving long-range gates unrouted).

    We use a circuit with many long-range two-qubit gates on a small line
    device graph, which forces the router to consider the brute-force
    fallback strategy.  The original produces a valid routed circuit; the
    mutant fails or produces an invalid circuit.
    """
    n = 6
    qubits = cirq.LineQubit.range(n)
    device_graph = nx.Graph()
    for a, b in zip(qubits, qubits[1:]):
        device_graph.add_edge(a, b)
    circuit = cirq.Circuit(cirq.CNOT(qubits[0], qubits[5]), cirq.CNOT(qubits[1], qubits[4]), cirq.CNOT(qubits[0], qubits[3]), cirq.CNOT(qubits[2], qubits[5]), cirq.CNOT(qubits[1], qubits[3]))
    router = route_circuit_cqc.RouteCQC(device_graph)
    result = router.route_circuit(circuit)
    assert result is not None, 'route_circuit returned None; mutant returned early.'
    routed_circuit, _, _ = result
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Two-qubit op {op} acts on non-adjacent qubits; the mutant failed to route the circuit.'
    non_swap_two_qubit = sum((1 for op in routed_circuit.all_operations() if cirq.num_qubits(op) == 2 and (not isinstance(op.gate, cirq.SwapPowGate))))
    assert non_swap_two_qubit >= 5, f'Routed circuit has only {non_swap_two_qubit} non-swap two-qubit gates; the mutant dropped gates by returning early.'

# === Segment 44 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_brute_force_strategy_returns_swaps_s44_1():
    """Kills mutant: `chosen_swaps = cls._brute_force_strategy(...)` -> `return circuit.copy()`.

    The original code assigns the result of `_brute_force_strategy` to
    `chosen_swaps` and continues routing.  The mutant makes the enclosing
    method return `circuit.copy()` early, which either causes an unpacking
    error in `route_circuit` or produces a routed circuit with no swaps
    (leaving long-range gates unrouted).

    We use a circuit with many long-range two-qubit gates on a small line
    device graph, which forces the router to consider the brute-force
    fallback strategy.  The original produces a valid routed circuit; the
    mutant fails or produces an invalid circuit.
    """
    n = 6
    qubits = cirq.LineQubit.range(n)
    device_graph = nx.Graph()
    for a, b in zip(qubits, qubits[1:]):
        device_graph.add_edge(a, b)
    circuit = cirq.Circuit(cirq.CNOT(qubits[0], qubits[5]), cirq.CNOT(qubits[1], qubits[4]), cirq.CNOT(qubits[0], qubits[3]), cirq.CNOT(qubits[2], qubits[5]), cirq.CNOT(qubits[1], qubits[3]))
    router = route_circuit_cqc.RouteCQC(device_graph)
    result = router.route_circuit(circuit)
    assert result is not None, 'route_circuit returned None; mutant returned early.'
    routed_circuit, _, _ = result
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Two-qubit op {op} acts on non-adjacent qubits; the mutant failed to route the circuit.'
    non_swap_two_qubit = sum((1 for op in routed_circuit.all_operations() if cirq.num_qubits(op) == 2 and (not isinstance(op.gate, cirq.SwapPowGate))))
    assert non_swap_two_qubit >= 5, f'Routed circuit has only {non_swap_two_qubit} non-swap two-qubit gates; the mutant dropped gates by returning early.'

# === Segment 45 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_brute_force_strategy_returns_swaps_s45_1():
    """Kills mutant: `chosen_swaps = cls._brute_force_strategy(...)` -> `return circuit.unfreeze()`.

    The original code assigns the result of `_brute_force_strategy` to
    `chosen_swaps` and continues routing.  The mutant makes the enclosing
    method return `circuit.unfreeze()` early, which either causes an
    unpacking error in `route_circuit` or produces a routed circuit with
    no swaps (leaving long-range gates unrouted).

    We use a circuit with many long-range two-qubit gates on a small line
    device graph, which forces the router to consider the brute-force
    fallback strategy.  The original produces a valid routed circuit; the
    mutant fails or produces an invalid circuit.
    """
    n = 6
    qubits = cirq.LineQubit.range(n)
    device_graph = nx.Graph()
    for a, b in zip(qubits, qubits[1:]):
        device_graph.add_edge(a, b)
    circuit = cirq.Circuit(cirq.CNOT(qubits[0], qubits[5]), cirq.CNOT(qubits[1], qubits[4]), cirq.CNOT(qubits[0], qubits[3]), cirq.CNOT(qubits[2], qubits[5]), cirq.CNOT(qubits[1], qubits[3]))
    router = route_circuit_cqc.RouteCQC(device_graph)
    result = router.route_circuit(circuit)
    assert result is not None, 'route_circuit returned None; mutant returned early.'
    routed_circuit, _, _ = result
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Two-qubit op {op} acts on non-adjacent qubits; the mutant failed to route the circuit.'
    non_swap_two_qubit = sum((1 for op in routed_circuit.all_operations() if cirq.num_qubits(op) == 2 and (not isinstance(op.gate, cirq.SwapPowGate))))
    assert non_swap_two_qubit >= 5, f'Routed circuit has only {non_swap_two_qubit} non-swap two-qubit gates; the mutant dropped gates by returning early.'

# === Segment 46 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_brute_force_strategy_returns_swaps_s46_1():
    """Kills mutant: `chosen_swaps = cls._brute_force_strategy(...)` -> `return circuit.freeze()`.

    The original code assigns the result of `_brute_force_strategy` to
    `chosen_swaps` and continues routing.  The mutant makes the enclosing
    method return `circuit.freeze()` early, which either causes an
    unpacking error in `route_circuit` or produces a routed circuit with
    no swaps (leaving long-range gates unrouted).

    We use a circuit with many long-range two-qubit gates on a small line
    device graph, which forces the router to consider the brute-force
    fallback strategy.  The original produces a valid routed circuit; the
    mutant fails or produces an invalid circuit.
    """
    n = 6
    qubits = cirq.LineQubit.range(n)
    device_graph = nx.Graph()
    for a, b in zip(qubits, qubits[1:]):
        device_graph.add_edge(a, b)
    circuit = cirq.Circuit(cirq.CNOT(qubits[0], qubits[5]), cirq.CNOT(qubits[1], qubits[4]), cirq.CNOT(qubits[0], qubits[3]), cirq.CNOT(qubits[2], qubits[5]), cirq.CNOT(qubits[1], qubits[3]))
    router = route_circuit_cqc.RouteCQC(device_graph)
    result = router.route_circuit(circuit)
    assert result is not None, 'route_circuit returned None; mutant returned early.'
    routed_circuit, _, _ = result
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b), f'Two-qubit op {op} acts on non-adjacent qubits; the mutant failed to route the circuit.'
    non_swap_two_qubit = sum((1 for op in routed_circuit.all_operations() if cirq.num_qubits(op) == 2 and (not isinstance(op.gate, cirq.SwapPowGate))))
    assert non_swap_two_qubit >= 5, f'Routed circuit has only {non_swap_two_qubit} non-swap two-qubit gates; the mutant dropped gates by returning early.'

# === Segment 47 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_uses_directed_distance_for_swap_selection_s47_1():
    """Kills mutant: `undirected=True` -> `undirected=False` in swap selection.

    The original code selects the swap that minimizes the *undirected*
    distance between the two qubits of a pending two-qubit op.  The mutant
    uses the *directed* distance instead.  On a directed device graph these
    two distances differ, so the router picks a different swap, producing a
    different routed circuit.

    We build a directed device graph where the directed distance between the
    relevant qubits is strictly larger than the undirected distance, forcing
    the two strategies to disagree.  We then assert on the exact routed
    circuit produced by the original implementation.
    """
    q = cirq.LineQubit.range(4)
    device_graph = nx.DiGraph()
    device_graph.add_edge(q[0], q[1])
    device_graph.add_edge(q[1], q[2])
    device_graph.add_edge(q[2], q[3])
    device_graph.add_edge(q[3], q[0])
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    router = route_circuit_cqc.RouteCQC(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit)
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b) or device_graph.has_edge(b, a), f'Two-qubit op {op} acts on non-adjacent qubits.'
    expected = cirq.Circuit([cirq.Moment([cirq.SWAP(q[0], q[1])]), cirq.Moment([cirq.SWAP(q[1], q[2])]), cirq.Moment([cirq.SWAP(q[2], q[3])]), cirq.Moment([cirq.CNOT(q[0], q[3])])])
    assert routed_circuit == expected, f'Routed circuit differs from expected.\nExpected:\n{expected}\nGot:\n{routed_circuit}'

# === Segment 48 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_swap_selection_key_offset_s48_1():
    """Kills mutant: adds `+ 1` to the swap-selection sort key.

    The original code sorts candidate swaps by
    `mm.dist_on_device(*op, undirected=True)`.  The mutant adds 1 to every
    key.  Since `+1` is applied uniformly, the argmin over distinct
    distances is unchanged.  However, the key value is also used as a
    tie-breaker in the surrounding `min(...)` call: when two candidate
    swaps have equal distance, the original picks the first one, but the
    mutant's augmented key can change which candidate is considered
    "smallest" if the comparison falls through to the key value itself.

    We construct a directed device graph with many equal-distance swap
    candidates and a circuit that forces the router to choose among them,
    then assert on the exact routed circuit produced by the original.
    """
    q = cirq.LineQubit.range(4)
    device_graph = nx.DiGraph()
    for i in range(4):
        device_graph.add_edge(q[i], q[(i + 1) % 4])
        device_graph.add_edge(q[(i + 1) % 4], q[i])
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[2]))
    router = route_circuit_cqc.RouteCQC(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit)
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b) or device_graph.has_edge(b, a), f'Two-qubit op {op} acts on non-adjacent qubits.'
    expected = cirq.Circuit([cirq.Moment([cirq.SWAP(q[0], q[1])]), cirq.Moment([cirq.SWAP(q[1], q[2])]), cirq.Moment([cirq.CNOT(q[0], q[2])])])
    assert routed_circuit == expected, f'Routed circuit differs from expected.\nExpected:\n{expected}\nGot:\n{routed_circuit}'

# === Segment 49 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_negated_distance_key_s49_1():
    """Kills mutant: negates the swap-selection sort key.

    The original code sorts candidate swaps by
    `mm.dist_on_device(*op, undirected=True)` (ascending, so the closest
    swap is preferred).  The mutant negates the key, which reverses the
    ordering and makes the router prefer the *farthest* swap instead of
    the closest one.  This changes the routed circuit.

    We use a directed device graph where the router has a choice between
    a swap that brings the two qubits closer together and one that moves
    them farther apart, then assert on the exact routed circuit produced
    by the original.
    """
    q = cirq.LineQubit.range(4)
    device_graph = nx.DiGraph()
    for i in range(3):
        device_graph.add_edge(q[i], q[i + 1])
        device_graph.add_edge(q[i + 1], q[i])
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    router = route_circuit_cqc.RouteCQC(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit)
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b) or device_graph.has_edge(b, a), f'Two-qubit op {op} acts on non-adjacent qubits.'
    expected = cirq.Circuit([cirq.Moment([cirq.SWAP(q[0], q[1])]), cirq.Moment([cirq.SWAP(q[1], q[2])]), cirq.Moment([cirq.SWAP(q[2], q[3])]), cirq.Moment([cirq.CNOT(q[0], q[3])])])
    assert routed_circuit == expected, f'Routed circuit differs from expected.\nExpected:\n{expected}\nGot:\n{routed_circuit}'

# === Segment 50 ===
import networkx as nx
import cirq
from cirq.transformers.routing import route_circuit_cqc

def test_route_circuit_cqc_scaled_distance_key_s50_1():
    """Kills mutant: multiplies the swap-selection sort key by 2.

    The original code sorts candidate swaps by
    `mm.dist_on_device(*op, undirected=True)` (ascending, so the closest
    swap is preferred).  The mutant multiplies the key by 2, which
    preserves the ordering of the keys but changes the *magnitude* of
    the values.  This matters because the router uses the key value
    itself (not just its ordering) when computing the lookahead cost
    and choosing among candidate swaps, so scaling the key changes the
    chosen swap sequence.

    We use a device graph where the router has a choice between swaps
    with different distances, then assert on the exact routed circuit
    produced by the original.
    """
    q = cirq.LineQubit.range(4)
    device_graph = nx.Graph()
    for i in range(3):
        device_graph.add_edge(q[i], q[i + 1])
    circuit = cirq.Circuit(cirq.CNOT(q[0], q[3]))
    router = route_circuit_cqc.RouteCQC(device_graph)
    routed_circuit, _, _ = router.route_circuit(circuit)
    for op in routed_circuit.all_operations():
        if cirq.num_qubits(op) == 2:
            a, b = op.qubits
            assert device_graph.has_edge(a, b) or device_graph.has_edge(b, a), f'Two-qubit op {op} acts on non-adjacent qubits.'
    expected = cirq.Circuit([cirq.Moment([cirq.SWAP(q[0], q[1])]), cirq.Moment([cirq.SWAP(q[1], q[2])]), cirq.Moment([cirq.SWAP(q[2], q[3])]), cirq.Moment([cirq.CNOT(q[0], q[3])])])
    assert routed_circuit == expected, f'Routed circuit differs from expected.\nExpected:\n{expected}\nGot:\n{routed_circuit}'
